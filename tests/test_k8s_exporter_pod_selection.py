"""Unit tests for Stage 2 active application pod identification in k8s_exporter."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from k8s_exporter.collector import (
    ExporterSnapshot,
    MetricsCollectorState,
    extract_pod_specs,
    format_prometheus_metrics,
)
from k8s_exporter.config import ExporterConfig
from k8s_exporter.pod_selector import (
    is_active_workload_pod,
    is_pod_ready,
    is_pod_terminating,
    select_active_workload_pods,
)


def _make_pod(
    name: str,
    *,
    namespace: str = "lstm-experiments",
    uid: Optional[str] = None,
    labels: Optional[Dict[str, str]] = None,
    phase: str = "Running",
    ready: Optional[bool] = True,
    container_ready: Optional[bool] = None,
    deletion_timestamp: Optional[str] = None,
    node_name: str = "minikube",
    container_name: str = "workload-engine",
) -> Dict[str, Any]:
    meta: Dict[str, Any] = {
        "name": name,
        "namespace": namespace,
        "uid": uid or f"uid-{namespace}-{name}",
        "labels": dict(labels or {}),
    }
    if deletion_timestamp is not None:
        meta["deletionTimestamp"] = deletion_timestamp

    conditions: List[Dict[str, str]] = []
    if ready is not None:
        conditions.append({"type": "Ready", "status": "True" if ready else "False"})

    status: Dict[str, Any] = {"phase": phase, "conditions": conditions}
    if container_ready is not None:
        status["containerStatuses"] = [{"name": container_name, "ready": container_ready}]

    return {
        "metadata": meta,
        "spec": {
            "nodeName": node_name,
            "containers": [
                {
                    "name": container_name,
                    "resources": {
                        "requests": {"cpu": "800m", "memory": "256Mi"},
                        "limits": {"cpu": "1", "memory": "512Mi"},
                    },
                }
            ],
        },
        "status": status,
    }


def _primary_pod(name: str, **kwargs: Any) -> Dict[str, Any]:
    labels = kwargs.pop("labels", None) or {
        "app": "workload-primary",
        "workload-group": "lstm-dataset",
    }
    return _make_pod(name, labels=labels, **kwargs)


def _standby_pod(
    name: str,
    *,
    promoted: bool,
    include_app_when_inactive: bool = False,
    **kwargs: Any,
) -> Dict[str, Any]:
    labels: Dict[str, str] = {
        "standby-pool": "standby-workload-primary",
        "standby-target": "workload-primary",
        "workload-group": "lstm-dataset",
        "workload-role": "standby",
        "standby-state": "active" if promoted else "inactive",
    }
    if promoted or include_app_when_inactive:
        labels["app"] = "workload-primary"
    return _make_pod(name, labels=labels, **kwargs)


class TestActivePodIdentification(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = ExporterConfig(cpu_denominator="limits", mem_denominator="limits")

    def test_one_active_primary_pod(self) -> None:
        pods = [_primary_pod("workload-primary-59dff7c796-77xcq")]
        selected = select_active_workload_pods(pods, self.cfg)
        self.assertEqual([p["metadata"]["name"] for p in selected], ["workload-primary-59dff7c796-77xcq"])

    def test_multiple_active_primary_replicas(self) -> None:
        pods = [
            _primary_pod("workload-primary-59dff7c796-77xcq"),
            _primary_pod("workload-primary-59dff7c796-5vqzv"),
            _primary_pod("workload-primary-59dff7c796-9abcd"),
        ]
        specs = extract_pod_specs(pods, self.cfg)
        self.assertEqual(
            sorted(specs.keys()),
            [
                ("lstm-experiments", "workload-primary-59dff7c796-5vqzv"),
                ("lstm-experiments", "workload-primary-59dff7c796-77xcq"),
                ("lstm-experiments", "workload-primary-59dff7c796-9abcd"),
            ],
        )

    def test_one_promoted_standby_pod(self) -> None:
        pods = [_standby_pod("standby-workload-primary-5b9556fc95-wx9w2", promoted=True)]
        selected = select_active_workload_pods(pods, self.cfg)
        self.assertEqual(
            [p["metadata"]["name"] for p in selected],
            ["standby-workload-primary-5b9556fc95-wx9w2"],
        )

    def test_multiple_primary_and_promoted_standby_pods(self) -> None:
        pods = [
            _primary_pod("workload-primary-59dff7c796-p1"),
            _primary_pod("workload-primary-59dff7c796-p2"),
            _standby_pod("standby-workload-primary-5b9556fc95-s1", promoted=True),
            _standby_pod("standby-workload-primary-5b9556fc95-s2", promoted=True),
        ]
        specs = extract_pod_specs(pods, self.cfg)
        self.assertEqual(len(specs), 4)
        self.assertEqual(
            sorted(pod for _, pod in specs.keys()),
            [
                "standby-workload-primary-5b9556fc95-s1",
                "standby-workload-primary-5b9556fc95-s2",
                "workload-primary-59dff7c796-p1",
                "workload-primary-59dff7c796-p2",
            ],
        )

    def test_inactive_standby_exclusion(self) -> None:
        pods = [
            _primary_pod("workload-primary-59dff7c796-77xcq"),
            _standby_pod("standby-workload-primary-5b9556fc95-wx9w2", promoted=False),
            # Even if `app=workload-primary` is mistakenly present while standby-state=inactive
            _standby_pod(
                "standby-workload-primary-5b9556fc95-stale",
                promoted=False,
                include_app_when_inactive=True,
            ),
            # Standby-pool pod missing standby-state=active
            _make_pod(
                "standby-workload-primary-5b9556fc95-nostate",
                labels={
                    "app": "workload-primary",
                    "standby-pool": "standby-workload-primary",
                    "workload-role": "standby",
                },
            ),
        ]
        selected = select_active_workload_pods(pods, self.cfg)
        self.assertEqual([p["metadata"]["name"] for p in selected], ["workload-primary-59dff7c796-77xcq"])

    def test_unready_pod_exclusion(self) -> None:
        pods = [
            _primary_pod("workload-primary-ready", ready=True),
            _primary_pod("workload-primary-notready-cond", ready=False),
            _primary_pod("workload-primary-missing-cond", ready=None),
            _primary_pod("workload-primary-pending", phase="Pending", ready=False),
            _primary_pod("workload-primary-ctr-unready", ready=True, container_ready=False),
            _standby_pod("standby-workload-primary-unready", promoted=True, ready=False),
        ]
        self.assertFalse(is_pod_ready(pods[1]))
        self.assertFalse(is_pod_ready(pods[2]))
        self.assertFalse(is_pod_ready(pods[3]))
        self.assertFalse(is_pod_ready(pods[4]))
        selected = select_active_workload_pods(pods, self.cfg)
        self.assertEqual([p["metadata"]["name"] for p in selected], ["workload-primary-ready"])

    def test_terminating_pod_exclusion(self) -> None:
        pods = [
            _primary_pod("workload-primary-active"),
            _primary_pod(
                "workload-primary-terminating",
                deletion_timestamp="2026-12-14T08:55:00Z",
                ready=True,
            ),
            _standby_pod(
                "standby-workload-primary-terminating",
                promoted=True,
                deletion_timestamp="2026-12-14T08:55:00Z",
                ready=True,
            ),
        ]
        self.assertTrue(is_pod_terminating(pods[1]))
        self.assertTrue(is_pod_terminating(pods[2]))
        selected = select_active_workload_pods(pods, self.cfg)
        self.assertEqual([p["metadata"]["name"] for p in selected], ["workload-primary-active"])

    def test_unrelated_workload_and_namespace_exclusion(self) -> None:
        pods = [
            _primary_pod("workload-primary-59dff7c796-77xcq"),
            _make_pod(
                "workload-secondary-675d557574-pnfss",
                labels={"app": "workload-secondary", "workload-group": "lstm-dataset"},
            ),
            _make_pod(
                "traffic-peer-84b67ff5c5-sprqj",
                labels={"app": "traffic-peer", "workload-group": "lstm-dataset"},
                container_name="peer-server",
            ),
            _make_pod(
                "k8s-metrics-exporter-5f887c9784-r9jzp",
                namespace="default",
                labels={"app": "k8s-metrics-exporter"},
                container_name="k8s-metrics-exporter",
            ),
            # Pod in wrong namespace even if labeled app=workload-primary
            _primary_pod("workload-primary-other-ns", namespace="default"),
        ]
        selected = select_active_workload_pods(pods, self.cfg)
        self.assertEqual([p["metadata"]["name"] for p in selected], ["workload-primary-59dff7c796-77xcq"])

    def test_uses_labels_not_pod_name_regex_exclusively(self) -> None:
        # Custom pod name without `workload-primary-` prefix is included if labels & readiness match
        custom_named_active = _primary_pod("canary-worker-01")
        # Pod named `workload-primary-*` without `app=workload-primary` label is excluded
        unlabeled_primary_name = _make_pod(
            "workload-primary-fake-01",
            labels={"app": "other-app"},
        )
        self.assertTrue(is_active_workload_pod(custom_named_active, self.cfg))
        self.assertFalse(is_active_workload_pod(unlabeled_primary_name, self.cfg))

    def test_collector_emits_all_six_features_preserving_individual_pod_labels(self) -> None:
        pods = [
            _primary_pod("workload-primary-p1", uid="uid-p1"),
            _standby_pod("standby-workload-primary-s1", promoted=True, uid="uid-s1"),
            _standby_pod("standby-workload-primary-warm", promoted=False, uid="uid-warm"),
            _make_pod(
                "workload-secondary-1",
                uid="uid-sec",
                labels={"app": "workload-secondary"},
            ),
        ]

        def _summary_at(ts_iso: str, rx: int, tx: int) -> Dict[str, Dict[str, Any]]:
            return {
                "minikube": {
                    "pods": [
                        {
                            "podRef": {"namespace": "lstm-experiments", "name": name, "uid": uid},
                            "network": {"rxBytes": rx, "txBytes": tx, "time": ts_iso},
                            "containers": [],
                        }
                        for name, uid in (
                            ("workload-primary-p1", "uid-p1"),
                            ("standby-workload-primary-s1", "uid-s1"),
                            ("standby-workload-primary-warm", "uid-warm"),
                            ("workload-secondary-1", "uid-sec"),
                        )
                    ]
                }
            }

        def _resource_at(ts_ms: int, cpu_p1: float, cpu_s1: float) -> Dict[str, str]:
            lines = [
                f'container_cpu_usage_seconds_total{{namespace="lstm-experiments",pod="workload-primary-p1",container="workload-engine"}} {cpu_p1} {ts_ms}',
                f'container_memory_working_set_bytes{{namespace="lstm-experiments",pod="workload-primary-p1",container="workload-engine"}} 134217728 {ts_ms}',
                f'container_start_time_seconds{{namespace="lstm-experiments",pod="workload-primary-p1",container="workload-engine"}} 1000 {ts_ms}',
                f'container_cpu_usage_seconds_total{{namespace="lstm-experiments",pod="standby-workload-primary-s1",container="workload-engine"}} {cpu_s1} {ts_ms}',
                f'container_memory_working_set_bytes{{namespace="lstm-experiments",pod="standby-workload-primary-s1",container="workload-engine"}} 67108864 {ts_ms}',
                f'container_start_time_seconds{{namespace="lstm-experiments",pod="standby-workload-primary-s1",container="workload-engine"}} 1000 {ts_ms}',
                f'container_cpu_usage_seconds_total{{namespace="lstm-experiments",pod="standby-workload-primary-warm",container="workload-engine"}} {cpu_p1} {ts_ms}',
                f'container_memory_working_set_bytes{{namespace="lstm-experiments",pod="standby-workload-primary-warm",container="workload-engine"}} 67108864 {ts_ms}',
                f'container_cpu_usage_seconds_total{{namespace="lstm-experiments",pod="workload-secondary-1",container="workload-engine"}} {cpu_p1} {ts_ms}',
                f'container_memory_working_set_bytes{{namespace="lstm-experiments",pod="workload-secondary-1",container="workload-engine"}} 67108864 {ts_ms}',
            ]
            return {"minikube": "\n".join(lines)}

        def _cadvisor_at(ts_ms: int, rd: int, wr: int) -> Dict[str, str]:
            lines = []
            for pod in (
                "workload-primary-p1",
                "standby-workload-primary-s1",
                "standby-workload-primary-warm",
                "workload-secondary-1",
            ):
                lines.append(
                    f'container_fs_reads_bytes_total{{namespace="lstm-experiments",pod="{pod}",container="workload-engine",device="/dev/vda1"}} {rd} {ts_ms}'
                )
                lines.append(
                    f'container_fs_writes_bytes_total{{namespace="lstm-experiments",pod="{pod}",container="workload-engine",device="/dev/vda1"}} {wr} {ts_ms}'
                )
            return {"minikube": "\n".join(lines)}

        state = MetricsCollectorState(self.cfg)
        # First poll establishes counter baselines
        state.process_poll(
            pods=pods,
            node_summaries=_summary_at("2026-12-14T08:00:00Z", 1000, 2000),
            node_resource_texts=_resource_at(1797235200000, 10.0, 20.0),
            now_epoch=1797235200.0,
            node_cadvisor_texts=_cadvisor_at(1797235200000, 5000, 3000),
        )
        # Second poll (15s later) emits all 6 features
        records = state.process_poll(
            pods=pods,
            node_summaries=_summary_at("2026-12-14T08:00:15Z", 16000, 32000),
            node_resource_texts=_resource_at(1797235215000, 16.0, 23.0),
            now_epoch=1797235215.0,
            node_cadvisor_texts=_cadvisor_at(1797235215000, 20000, 18000),
        )

        self.assertEqual(
            [r.pod for r in records],
            ["standby-workload-primary-s1", "workload-primary-p1"],
        )
        prom_text = format_prometheus_metrics(
            ExporterSnapshot(
                up=1,
                scrape_errors_total=0,
                scrape_duration_seconds=0.01,
                skipped_containers_total={},
                records=records,
                collected_at_epoch=1797235215.0,
            )
        )

        for feat in (
            "cpu_util_percent",
            "mem_util_percent",
            "net_in_bps",
            "net_out_bps",
            "disk_read_bytes_per_sec",
            "disk_write_bytes_per_sec",
        ):
            self.assertIn(
                f'{feat}{{namespace="lstm-experiments",pod="workload-primary-p1",container="workload-engine"}}',
                prom_text,
            )
            self.assertIn(
                f'{feat}{{namespace="lstm-experiments",pod="standby-workload-primary-s1",container="workload-engine"}}',
                prom_text,
            )
        self.assertNotIn("standby-workload-primary-warm", prom_text)
        self.assertNotIn("workload-secondary-1", prom_text)
        self.assertIn(
            'workload_pod_active{namespace="lstm-experiments",pod="workload-primary-p1",container="workload-engine"} 1',
            prom_text,
        )
        self.assertIn(
            'workload_pod_active{namespace="lstm-experiments",pod="standby-workload-primary-s1",container="workload-engine"} 1',
            prom_text,
        )

    def test_inventory_metric_emitted_even_when_resource_metrics_missing(self) -> None:
        pods = [
            _primary_pod("workload-primary-p1", uid="uid-p1"),
            _standby_pod("standby-workload-primary-s1", promoted=True, uid="uid-s1"),
        ]

        class _FakeClient:
            def list_nodes(self) -> List[str]:
                return ["minikube"]

            def list_pods(self) -> List[Dict[str, Any]]:
                return pods

            def get_node_stats_summary(self, node: str) -> Dict[str, Any]:
                # Deliberately omit network counters for p1 and all metrics for s1
                return {"pods": []}

            def get_node_metrics_resource(self, node: str) -> str:
                # Only memory for p1; CPU and disk completely missing
                return (
                    'container_memory_working_set_bytes{namespace="lstm-experiments",'
                    'pod="workload-primary-p1",container="workload-engine"} 134217728 1797235200000\n'
                )

            def get_node_metrics_cadvisor(self, node: str) -> str:
                return ""

        state = MetricsCollectorState(self.cfg)
        snap = state.collect_once(_FakeClient())
        prom_text = format_prometheus_metrics(snap)

        self.assertEqual(snap.up, 1)
        self.assertIn(
            'workload_pod_active{namespace="lstm-experiments",pod="workload-primary-p1",container="workload-engine"} 1',
            prom_text,
        )
        self.assertIn(
            'workload_pod_active{namespace="lstm-experiments",pod="standby-workload-primary-s1",container="workload-engine"} 1',
            prom_text,
        )
        self.assertNotIn('cpu_util_percent{namespace="lstm-experiments",pod="standby-workload-primary-s1"', prom_text)

    def test_application_pod_state_and_role_counts(self) -> None:
        from k8s_exporter.collector import ExporterSnapshot

        pods = [
            _primary_pod("workload-primary-p1", uid="uid-p1"),
            _standby_pod("standby-workload-primary-warm", promoted=False, uid="uid-warm"),
            _make_pod("workload-secondary-1", uid="uid-sec", labels={"app": "workload-secondary"}),
            _make_pod("prometheus-0", namespace="project-system", uid="uid-prom", labels={"app": "prometheus"}),
        ]
        state = MetricsCollectorState(self.cfg)
        state.process_poll(pods=pods, node_summaries={}, node_resource_texts={}, now_epoch=1797235200.0)
        snap_ok = ExporterSnapshot(
            up=1,
            scrape_errors_total=0,
            scrape_duration_seconds=0.1,
            skipped_containers_total={},
            records=[],
            collected_at_epoch=1797235200.0,
            active_pods=list(state.last_active_pods),
            app_pod_states=list(state.last_app_pod_states),
        )
        prom_ok = format_prometheus_metrics(snap_ok)
        self.assertIn('workload_app_role_pods{namespace="lstm-experiments",role="active_primary"} 1', prom_ok)
        self.assertIn('workload_app_role_pods{namespace="lstm-experiments",role="promoted_standby"} 0', prom_ok)
        self.assertIn('workload_app_role_pods{namespace="lstm-experiments",role="inactive_standby"} 1', prom_ok)
        self.assertIn('workload_app_pod_state{namespace="lstm-experiments",pod="standby-workload-primary-warm",role="inactive_standby",ready="true"} 1', prom_ok)
        self.assertIn('workload_app_pod_state{namespace="lstm-experiments",pod="workload-secondary-1",role="workload_secondary",ready="true"} 1', prom_ok)
        self.assertNotIn("prometheus-0", prom_ok)

        snap_err = ExporterSnapshot(
            up=0,
            scrape_errors_total=1,
            scrape_duration_seconds=0.1,
            skipped_containers_total={},
            records=[],
            collected_at_epoch=1797235200.0,
        )
        prom_err = format_prometheus_metrics(snap_err)
        self.assertNotIn("workload_app_role_pods", prom_err)
        self.assertNotIn("workload_app_pod_state", prom_err)


if __name__ == "__main__":
    unittest.main()
