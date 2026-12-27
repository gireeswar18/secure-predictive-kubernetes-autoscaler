"""Unit tests for Stage 3, 3.1, 3.2, and 3.2.2 multi-pod raw-sample collection and aggregation."""

from __future__ import annotations

from pathlib import Path
import re
import sys
import unittest
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from k8s_exporter.collector import MetricsCollectorState, format_prometheus_metrics
from k8s_exporter.config import ExporterConfig
from src.autoscaler.config import AutoscalerConfig, FEATURES_6, PredictorConfig, PrometheusConfig
from src.autoscaler.predictor import CPUPredictor
from src.autoscaler.prom_aggregation import (
    RawMetricSample,
    WindowValidationError,
    build_feature_range_vector_promql,
    build_inventory_promql,
    deduplicate_pod_samples,
    partition_samples_half_open,
)
from src.autoscaler.prom_window_fetcher import PromWindowFetcher
from src.collect_k8s_workload_15m import build_verified_sequence, collect_sequence, collect_step


class MockPrometheusTSDB:
    """In-memory Prometheus simulator supporting instant inventory and raw range-vector matrices."""

    def __init__(
        self,
        namespace: str = "lstm-experiments",
        container: str = "workload-engine",
    ) -> None:
        self.namespace = namespace
        self.container = container
        # ts -> pod -> [active_val, ...]
        self.inventory_bins: Dict[int, Dict[str, List[Any]]] = {}
        # (pod, feat, instance) -> [(sample_ts, value), ...]
        self.series: Dict[Tuple[str, str, str], List[Tuple[float, Any]]] = {}
        self.queries_seen: List[Tuple[str, str]] = []

    def add_pod_bin(
        self,
        ts: int,
        pod: str,
        *,
        active: Optional[float] = 1.0,
        feature_values: Optional[Dict[str, float]] = None,
        scrapes_per_feature: Optional[Dict[str, int]] = None,
        instance: str = "10.244.0.5:9100",
        raw_samples: Optional[Dict[str, List[Tuple[str, Any]]]] = None,
        tick_samples: Optional[Dict[str, List[Tuple[int, str, Any]]]] = None,
        timestamped_samples: Optional[Dict[str, List[Tuple[float, str, Any]]]] = None,
    ) -> None:
        if active is not None:
            self.inventory_bins.setdefault(ts, {}).setdefault(pod, []).append(active)

        if timestamped_samples is not None:
            for feat, triples in timestamped_samples.items():
                for sample_ts, inst, val in triples:
                    self.series.setdefault((pod, feat, inst), []).append((float(sample_ts), val))
            return

        if tick_samples is not None:
            for feat, triples in tick_samples.items():
                for tick_idx, inst, val in triples:
                    sample_ts = float(ts - 885 + int(tick_idx) * 15)
                    self.series.setdefault((pod, feat, inst), []).append((sample_ts, val))
            return

        if raw_samples is not None:
            for feat, pairs in raw_samples.items():
                for idx, (inst, val) in enumerate(pairs):
                    sample_ts = float(ts - 885 + idx * 15)
                    self.series.setdefault((pod, feat, inst), []).append((sample_ts, val))
            return

        if feature_values is not None:
            for feat, val in feature_values.items():
                cnt = (scrapes_per_feature or {}).get(feat, 60)
                for tick_idx in range(cnt):
                    sample_ts = float(ts - 885 + tick_idx * 15)
                    self.series.setdefault((pod, feat, instance), []).append((sample_ts, val))

    def _eval_inventory_at(self, ts: int) -> List[Dict[str, Any]]:
        pods_at_ts = self.inventory_bins.get(ts, {})
        results: List[Dict[str, Any]] = []
        for pod, vals in sorted(pods_at_ts.items()):
            if not vals:
                continue
            if any(not isinstance(v, (int, float)) or not np.isfinite(v) for v in vals):
                agg = str(vals[0])
            else:
                agg = str(max(float(v) for v in vals))
            results.append(
                {
                    "metric": {"namespace": self.namespace, "pod": pod, "container": self.container},
                    "value": [ts, agg],
                }
            )
        return results

    def _eval_range_vector(self, feat: str, eval_ts: int, window_sec: int) -> List[Dict[str, Any]]:
        # Prometheus range selectors `[W]` at `time=T` return `[T - W, T]` (inclusive on both ends).
        start_inc = float(eval_ts - window_sec)
        end_inc = float(eval_ts)
        results: List[Dict[str, Any]] = []
        for (pod, s_feat, inst), pts in sorted(self.series.items()):
            if s_feat != feat:
                continue
            selected = [[t, str(v) if isinstance(v, str) else v] for t, v in sorted(pts, key=lambda x: x[0]) if start_inc <= t <= end_inc]
            if selected:
                results.append(
                    {
                        "metric": {
                            "namespace": self.namespace,
                            "pod": pod,
                            "container": self.container,
                            "instance": inst,
                        },
                        "values": selected,
                    }
                )
        return results

    def __call__(self, endpoint: str, params: Dict[str, str]) -> Dict[str, Any]:
        query = params["query"]
        self.queries_seen.append((endpoint, query))

        if endpoint == "query":
            ts = int(params["time"])
            if "workload_pod_active" in query:
                return {"status": "success", "data": {"resultType": "vector", "result": self._eval_inventory_at(ts)}}
            m = re.match(r"^([a-zA-Z0-9_]+)\{[^}]*\}\[(\d+)(m|s)\]$", query)
            if m:
                feat = m.group(1)
                dur = int(m.group(2)) * (60 if m.group(3) == "m" else 1)
                return {"status": "success", "data": {"resultType": "matrix", "result": self._eval_range_vector(feat, ts, dur)}}
            raise AssertionError(f"Unexpected PromQL instant query: {query}")

        if endpoint == "query_range":
            start = int(params["start"])
            end = int(params["end"])
            step = int(params["step"])
            if "workload_pod_active" not in query:
                raise AssertionError(f"Unexpected PromQL range query (expected inventory only): {query}")
            by_pod: Dict[str, List[List[Any]]] = {}
            for ts in range(start, end + 1, step):
                for item in self._eval_inventory_at(ts):
                    pod = item["metric"]["pod"]
                    by_pod.setdefault(pod, []).append(item["value"])
            matrix = [
                {
                    "metric": {"namespace": self.namespace, "pod": pod, "container": self.container},
                    "values": vals,
                }
                for pod, vals in sorted(by_pod.items())
            ]
            return {"status": "success", "data": {"resultType": "matrix", "result": matrix}}

        raise AssertionError(f"Unsupported endpoint: {endpoint}")


def _feat_dict(
    cpu: float = 30.0,
    mem: float = 25.0,
    net_in: float = 200_000.0,
    net_out: float = 180_000.0,
    disk_r: float = 1_500_000.0,
    disk_w: float = 800_000.0,
) -> Dict[str, float]:
    return {
        "cpu_util_percent": cpu,
        "mem_util_percent": mem,
        "net_in_bps": net_in,
        "net_out_bps": net_out,
        "disk_read_bytes_per_sec": disk_r,
        "disk_write_bytes_per_sec": disk_w,
    }


def _k8s_pod(
    name: str,
    *,
    labels: Dict[str, str],
    ready: bool = True,
    deletion_ts: Optional[str] = None,
) -> Dict[str, Any]:
    meta: Dict[str, Any] = {
        "namespace": "lstm-experiments",
        "name": name,
        "uid": f"uid-{name}",
        "labels": labels,
    }
    if deletion_ts:
        meta["deletionTimestamp"] = deletion_ts
    return {
        "metadata": meta,
        "spec": {
            "nodeName": "minikube",
            "containers": [
                {
                    "name": "workload-engine",
                    "resources": {
                        "requests": {"cpu": "800m", "memory": "256Mi"},
                        "limits": {"cpu": "1", "memory": "512Mi"},
                    },
                }
            ],
        },
        "status": {
            "phase": "Running",
            "conditions": [{"type": "Ready", "status": "True" if ready else "False"}],
        },
    }


class TestStage3MultipodAggregation(unittest.TestCase):
    TS0 = 1796904000

    def _populate_10_bins(self, db: MockPrometheusTSDB, pods_fn) -> List[int]:
        ts_list = [self.TS0 + i * 900 for i in range(10)]
        for idx, ts in enumerate(ts_list):
            pods_fn(db, idx, ts)
        return ts_list

    def test_01_one_active_primary_pod(self) -> None:
        db = MockPrometheusTSDB()
        feats = _feat_dict(cpu=32.5, mem=28.0, net_in=150_000.0, net_out=140_000.0, disk_r=900_000.0, disk_w=400_000.0)
        db.add_pod_bin(self.TS0, "workload-primary-59dff7c796-77xcq", feature_values=feats)

        row = collect_step(self.TS0, query_fn=db)
        self.assertEqual(row["active_pod_count"], 1)
        self.assertEqual(row["min_scrape_count_15m"], 60)
        for k, v in feats.items():
            self.assertAlmostEqual(row[k], v, places=5)

    def test_02_multiple_active_primary_replicas_per_replica_mean_not_sum(self) -> None:
        db = MockPrometheusTSDB()
        f1 = _feat_dict(cpu=20.0, mem=20.0, net_in=100_000.0, net_out=120_000.0, disk_r=1_000_000.0, disk_w=500_000.0)
        f2 = _feat_dict(cpu=40.0, mem=30.0, net_in=300_000.0, net_out=240_000.0, disk_r=3_000_000.0, disk_w=1_500_000.0)
        db.add_pod_bin(self.TS0, "workload-primary-59dff7c796-p1", feature_values=f1)
        db.add_pod_bin(self.TS0, "workload-primary-59dff7c796-p2", feature_values=f2)

        row = collect_step(self.TS0, query_fn=db)
        self.assertEqual(row["active_pod_count"], 2)
        for k in FEATURES_6:
            expected = (f1[k] + f2[k]) / 2.0
            self.assertAlmostEqual(row[k], expected, places=5)

    def test_03_primary_replicas_plus_promoted_standby_pods(self) -> None:
        db = MockPrometheusTSDB()
        f_pri = _feat_dict(cpu=45.0, mem=30.0, net_in=200_000.0, net_out=200_000.0, disk_r=2_000_000.0, disk_w=1_000_000.0)
        f_stb = _feat_dict(cpu=35.0, mem=20.0, net_in=100_000.0, net_out=100_000.0, disk_r=1_000_000.0, disk_w=500_000.0)
        db.add_pod_bin(self.TS0, "workload-primary-59dff7c796-p1", feature_values=f_pri)
        db.add_pod_bin(self.TS0, "standby-workload-primary-5b9556fc95-wx9w2", feature_values=f_stb)

        row = collect_step(self.TS0, query_fn=db)
        self.assertEqual(row["active_pod_count"], 2)
        self.assertIn("standby-workload-primary-5b9556fc95-wx9w2", row["included_pods"])
        self.assertAlmostEqual(row["cpu_util_percent"], 40.0, places=5)
        self.assertAlmostEqual(row["net_in_bps"], 150_000.0, places=5)
        self.assertAlmostEqual(row["disk_write_bytes_per_sec"], 750_000.0, places=5)

    def test_04_and_05_inactive_standby_unready_terminating_and_unrelated_excluded(self) -> None:
        exp_cfg = ExporterConfig(cpu_denominator="limits", mem_denominator="limits")
        pods = [
            _k8s_pod("workload-primary-p1", labels={"app": "workload-primary"}),
            _k8s_pod(
                "standby-workload-primary-active",
                labels={"app": "workload-primary", "standby-pool": "standby-workload-primary", "workload-role": "standby", "standby-state": "active"},
            ),
            _k8s_pod(
                "standby-workload-primary-inactive",
                labels={"standby-pool": "standby-workload-primary", "workload-role": "standby", "standby-state": "inactive"},
            ),
            _k8s_pod("workload-primary-unready", labels={"app": "workload-primary"}, ready=False),
            _k8s_pod("workload-primary-terminating", labels={"app": "workload-primary"}, deletion_ts="2026-12-14T09:00:00Z"),
            _k8s_pod("workload-secondary-1", labels={"app": "workload-secondary"}),
        ]

        class _Client:
            def list_nodes(self):
                return ["minikube"]

            def list_pods(self):
                return pods

            def get_node_stats_summary(self, _n):
                return {"pods": []}

            def get_node_metrics_resource(self, _n):
                return ""

            def get_node_metrics_cadvisor(self, _n):
                return ""

        snap = MetricsCollectorState(exp_cfg).collect_once(_Client())
        prom_text = format_prometheus_metrics(snap)
        self.assertIn('workload_pod_active{namespace="lstm-experiments",pod="workload-primary-p1",container="workload-engine"} 1', prom_text)
        self.assertIn('workload_pod_active{namespace="lstm-experiments",pod="standby-workload-primary-active",container="workload-engine"} 1', prom_text)
        self.assertNotIn("standby-workload-primary-inactive", prom_text)
        self.assertNotIn("workload-primary-unready", prom_text)
        self.assertNotIn("workload-primary-terminating", prom_text)
        self.assertNotIn("workload-secondary-1", prom_text)

    def test_06_different_scrape_counts_across_pods_equal_pod_weight(self) -> None:
        db = MockPrometheusTSDB()
        f1 = _feat_dict(cpu=40.0)
        f2 = _feat_dict(cpu=20.0)
        db.add_pod_bin(self.TS0, "workload-primary-p1", feature_values=f1, scrapes_per_feature={f: 60 for f in FEATURES_6})
        db.add_pod_bin(self.TS0, "workload-primary-p2", feature_values=f2, scrapes_per_feature={f: 52 for f in FEATURES_6})

        row = collect_step(self.TS0, query_fn=db)
        self.assertAlmostEqual(row["cpu_util_percent"], 30.0, places=5)
        self.assertEqual(row["min_scrape_count_15m"], 52)

    def test_07_one_pod_under_50_scrapes_marks_bin_incomplete_not_masked_by_max(self) -> None:
        db = MockPrometheusTSDB()
        db.add_pod_bin(self.TS0, "workload-primary-p1", feature_values=_feat_dict(cpu=40.0), scrapes_per_feature={f: 60 for f in FEATURES_6})
        db.add_pod_bin(self.TS0, "workload-primary-p2", feature_values=_feat_dict(cpu=20.0), scrapes_per_feature={f: 49 for f in FEATURES_6})

        with self.assertRaises(WindowValidationError) as ctx:
            collect_step(self.TS0, query_fn=db)
        self.assertIn("49 unique scrapes < required 50", str(ctx.exception))

        row_excl = collect_step(self.TS0, allow_incomplete_pod_exclusion=True, query_fn=db)
        self.assertEqual(row_excl["included_pod_count"], 1)
        self.assertAlmostEqual(row_excl["cpu_util_percent"], 40.0, places=5)

    def test_08_missing_one_feature_from_one_pod_marks_bin_incomplete(self) -> None:
        db = MockPrometheusTSDB()
        db.add_pod_bin(self.TS0, "workload-primary-p1", feature_values=_feat_dict())
        incomplete_feats = _feat_dict()
        del incomplete_feats["disk_write_bytes_per_sec"]
        db.add_pod_bin(self.TS0, "standby-workload-primary-s1", feature_values=incomplete_feats)

        with self.assertRaises(WindowValidationError) as ctx:
            collect_step(self.TS0, query_fn=db)
        self.assertIn("Missing disk_write_bytes_per_sec", str(ctx.exception))

    def test_09_exporter_restart_multiple_instances_sample_weighted_per_pod(self) -> None:
        db = MockPrometheusTSDB()
        raw = {
            "cpu_util_percent": [("10.244.0.5:9100", 30.0)] * 25 + [("10.244.0.12:9100", 50.0)] * 35,
            "mem_util_percent": [("10.244.0.5:9100", 20.0)] * 25 + [("10.244.0.12:9100", 40.0)] * 35,
            "net_in_bps": [("10.244.0.5:9100", 100_000.0)] * 25 + [("10.244.0.12:9100", 200_000.0)] * 35,
            "net_out_bps": [("10.244.0.5:9100", 100_000.0)] * 25 + [("10.244.0.12:9100", 200_000.0)] * 35,
            "disk_read_bytes_per_sec": [("10.244.0.5:9100", 1_000_000.0)] * 25 + [("10.244.0.12:9100", 2_000_000.0)] * 35,
            "disk_write_bytes_per_sec": [("10.244.0.5:9100", 500_000.0)] * 25 + [("10.244.0.12:9100", 1_500_000.0)] * 35,
        }
        db.add_pod_bin(self.TS0, "workload-primary-p1", active=1.0, raw_samples=raw)

        row = collect_step(self.TS0, query_fn=db)
        self.assertEqual(row["min_scrape_count_15m"], 60)
        self.assertAlmostEqual(row["cpu_util_percent"], (25 * 30.0 + 35 * 50.0) / 60.0, places=5)
        self.assertAlmostEqual(row["mem_util_percent"], (25 * 20.0 + 35 * 40.0) / 60.0, places=5)

        for _, q in db.queries_seen:
            self.assertNotIn("instance=", q)
            self.assertNotIn("last_over_time", q)
            self.assertNotIn("[15m:15s]", q)

    def test_10_missing_active_pod_inventory_entry(self) -> None:
        db_empty = MockPrometheusTSDB()
        db_empty.add_pod_bin(self.TS0, "workload-primary-p1", active=None, feature_values=_feat_dict())
        with self.assertRaises(WindowValidationError) as ctx_a:
            collect_step(self.TS0, query_fn=db_empty)
        self.assertIn("Missing active-pod inventory", str(ctx_a.exception))

        db_zero = MockPrometheusTSDB()
        db_zero.add_pod_bin(self.TS0, "workload-primary-p1", active=0.0, feature_values=_feat_dict())
        with self.assertRaises(WindowValidationError) as ctx_b:
            collect_step(self.TS0, query_fn=db_zero)
        self.assertIn("Missing active-pod inventory", str(ctx_b.exception))

        def _err_query(endpoint: str, params: Dict[str, str]) -> Dict[str, Any]:
            if "workload_pod_active" in params["query"]:
                return {"status": "error", "error": "prometheus unavailable"}
            return db_empty(endpoint, params)

        with self.assertRaises(WindowValidationError):
            collect_step(self.TS0, query_fn=_err_query)

    def test_11_non_finite_metric_values_rejected(self) -> None:
        db = MockPrometheusTSDB()
        raw = {f: [("10.244.0.5:9100", 10.0)] * 60 for f in FEATURES_6}
        raw["cpu_util_percent"][10] = ("10.244.0.5:9100", "NaN")
        db.add_pod_bin(self.TS0, "workload-primary-p1", active=1.0, raw_samples=raw)

        with self.assertRaises(WindowValidationError) as ctx:
            collect_step(self.TS0, query_fn=db)
        self.assertIn("Non-finite", str(ctx.exception))

        db_inv = MockPrometheusTSDB()
        db_inv.add_pod_bin(self.TS0, "workload-primary-p1", active="Inf", feature_values=_feat_dict())  # type: ignore[arg-type]
        with self.assertRaises(WindowValidationError):
            collect_step(self.TS0, query_fn=db_inv)

    def test_12_ten_consecutive_complete_bins_and_lstm_compatibility(self) -> None:
        db = MockPrometheusTSDB()
        ts_list = self._populate_10_bins(
            db,
            lambda d, i, ts: (
                d.add_pod_bin(ts, "workload-primary-p1", feature_values=_feat_dict(cpu=30.0 + i)),
                d.add_pod_bin(ts, "standby-workload-primary-s1", feature_values=_feat_dict(cpu=20.0 + i)),
            ),
        )

        rows, X_seq, ts_arr = collect_sequence(ts_list, query_fn=db)
        self.assertEqual(len(rows), 10)
        self.assertEqual(X_seq.shape, (1, 10, 6))
        self.assertEqual(X_seq.dtype, np.float32)
        self.assertTrue(np.array_equal(ts_arr, np.asarray(ts_list, dtype=np.int64)))

        fetcher = PromWindowFetcher(PrometheusConfig(), query_fn=db)
        window = fetcher.fetch_latest_window(end_ts=ts_list[-1])
        pred = CPUPredictor(PredictorConfig()).predict(window)
        self.assertTrue(np.isfinite(pred.predicted_cpu_util_percent))

    def test_13_one_incomplete_bin_breaks_sequence_continuity(self) -> None:
        db = MockPrometheusTSDB()
        ts_list = self._populate_10_bins(
            db,
            lambda d, i, ts: d.add_pod_bin(
                ts,
                "workload-primary-p1",
                feature_values=_feat_dict(cpu=30.0 + i),
                scrapes_per_feature={f: (35 if i == 5 else 60) for f in FEATURES_6},
            ),
        )

        fetcher = PromWindowFetcher(PrometheusConfig(), query_fn=db)
        with self.assertRaises(WindowValidationError):
            fetcher.fetch_latest_window(end_ts=ts_list[-1])

        rows = []
        for idx, ts in enumerate(ts_list):
            if idx == 5:
                rows.append({"time_stamp": ts, "is_complete": False, "validation_error": "35 < 50"})
            else:
                rows.append(collect_step(ts, query_fn=db))
        with self.assertRaises(WindowValidationError):
            build_verified_sequence(rows)

    def test_14_standalone_collector_and_autoscaler_fetcher_exact_agreement(self) -> None:
        db = MockPrometheusTSDB()
        ts_list = self._populate_10_bins(
            db,
            lambda d, i, ts: (
                d.add_pod_bin(
                    ts,
                    "workload-primary-p1",
                    feature_values=_feat_dict(
                        cpu=32.0 + i * 0.5,
                        mem=24.0 + i * 0.3,
                        net_in=180_000.0 + i * 1_000.0,
                        net_out=170_000.0 + i * 900.0,
                        disk_r=1_200_000.0 + i * 10_000.0,
                        disk_w=600_000.0 + i * 5_000.0,
                    ),
                    scrapes_per_feature={f: 60 for f in FEATURES_6},
                ),
                d.add_pod_bin(
                    ts,
                    "standby-workload-primary-s1",
                    feature_values=_feat_dict(
                        cpu=28.0 + i * 0.5,
                        mem=20.0 + i * 0.2,
                        net_in=140_000.0 + i * 800.0,
                        net_out=130_000.0 + i * 700.0,
                        disk_r=800_000.0 + i * 8_000.0,
                        disk_w=400_000.0 + i * 4_000.0,
                    ),
                    scrapes_per_feature={f: 55 for f in FEATURES_6},
                ),
            ),
        )

        rows, X_collector, ts_collector = collect_sequence(ts_list, query_fn=db)
        fetcher = PromWindowFetcher(PrometheusConfig(), query_fn=db)
        window = fetcher.fetch_latest_window(end_ts=ts_list[-1])

        np.testing.assert_allclose(X_collector, window.X, rtol=1e-6, atol=1e-5)
        self.assertTrue(np.array_equal(ts_collector, window.timestamps))
        for idx, row in enumerate(rows):
            self.assertEqual(
                row["min_scrape_count_15m"],
                min(window.scrape_counts_per_step[idx].values()),
            )

        latest_bin = fetcher.fetch_single_bin(ts_list[-1])
        self.assertAlmostEqual(latest_bin.feature_values["cpu_util_percent"], float(X_collector[0, -1, 0]), places=4)
        self.assertEqual(latest_bin.min_scrape_count_15m, 55)

        sel = 'namespace="lstm-experiments",container="workload-engine"'
        self.assertEqual(
            build_inventory_promql("workload_pod_active", sel, "15m"),
            f"max by (namespace, pod, container) (workload_pod_active{{{sel}}})",
        )
        self.assertEqual(
            build_feature_range_vector_promql("cpu_util_percent", sel, "15m"),
            f"cpu_util_percent{{{sel}}}[15m]",
        )

    def test_15_stage3_1_inventory_freshness_deactivated_standby_and_replaced_pod_excluded(self) -> None:
        db = MockPrometheusTSDB()
        db.add_pod_bin(
            self.TS0,
            "workload-primary-p1",
            active=1.0,
            feature_values=_feat_dict(cpu=42.0, net_in=200_000.0),
        )
        db.add_pod_bin(
            self.TS0,
            "standby-workload-primary-s1",
            active=None,
            feature_values=_feat_dict(cpu=10.0, net_in=50_000.0),
            scrapes_per_feature={f: 40 for f in FEATURES_6},
        )
        db.add_pod_bin(
            self.TS0,
            "workload-primary-old",
            active=None,
            feature_values=_feat_dict(cpu=90.0, net_in=900_000.0),
            scrapes_per_feature={f: 30 for f in FEATURES_6},
        )

        row = collect_step(self.TS0, query_fn=db)
        self.assertEqual(row["active_pods"], "workload-primary-p1")
        self.assertEqual(row["included_pods"], "workload-primary-p1")
        self.assertAlmostEqual(row["cpu_util_percent"], 42.0, places=5)
        self.assertAlmostEqual(row["net_in_bps"], 200_000.0, places=5)

        ts_next = self.TS0 + 900
        db.add_pod_bin(ts_next, "workload-primary-p1", active=1.0, feature_values=_feat_dict(cpu=40.0))
        db.add_pod_bin(
            ts_next,
            "standby-workload-primary-s1",
            active=1.0,
            feature_values=_feat_dict(cpu=30.0),
            scrapes_per_feature={f: 55 for f in FEATURES_6},
        )
        row_next = collect_step(ts_next, query_fn=db)
        self.assertEqual(row_next["active_pod_count"], 2)
        self.assertAlmostEqual(row_next["cpu_util_percent"], 35.0, places=5)
        self.assertEqual(row_next["min_scrape_count_15m"], 55)


class TestStage32InstanceDeduplication(unittest.TestCase):
    TS0 = 1796904000

    def test_01_single_exporter_instance_normal_pod(self) -> None:
        db = MockPrometheusTSDB()
        feats = _feat_dict(cpu=33.0, mem=27.0)
        db.add_pod_bin(self.TS0, "workload-primary-p1", active=1.0, feature_values=feats, instance="10.244.0.5:9100")

        row = collect_step(self.TS0, query_fn=db)
        self.assertEqual(row["min_scrape_count_15m"], 60)
        self.assertAlmostEqual(row["cpu_util_percent"], 33.0, places=5)
        self.assertAlmostEqual(row["mem_util_percent"], 27.0, places=5)

    def test_02_two_overlapping_exporter_instances_do_not_double_weight_or_inflate_count(self) -> None:
        db = MockPrometheusTSDB()
        tick_samples = {}
        for feat in FEATURES_6:
            if feat == "cpu_util_percent":
                s = (
                    [(t, "10.244.0.5:9100", 10.0) for t in range(0, 20)]
                    + [(t, "10.244.0.5:9100", 40.0) for t in range(20, 40)]
                    + [(t, "10.244.0.12:9100", 40.0) for t in range(20, 40)]
                    + [(t, "10.244.0.12:9100", 10.0) for t in range(40, 60)]
                )
            else:
                base = _feat_dict()[feat]
                s = (
                    [(t, "10.244.0.5:9100", base) for t in range(0, 40)]
                    + [(t, "10.244.0.12:9100", base) for t in range(20, 60)]
                )
            tick_samples[feat] = s

        db.add_pod_bin(self.TS0, "workload-primary-p1", active=1.0, tick_samples=tick_samples)
        db.add_pod_bin(self.TS0, "workload-primary-p1", active=1.0)

        row = collect_step(self.TS0, query_fn=db)
        self.assertEqual(row["min_scrape_count_15m"], 60)
        self.assertAlmostEqual(row["cpu_util_percent"], 20.0, places=5)

    def test_03_exporter_restart_within_15m_preserves_valid_observations(self) -> None:
        db = MockPrometheusTSDB()
        tick_samples = {}
        for feat in FEATURES_6:
            if feat == "cpu_util_percent":
                s = (
                    [(t, "10.244.0.5:9100", 30.0) for t in range(0, 25)]
                    + [(t, "10.244.0.12:9100", 50.0) for t in range(28, 60)]
                )
            else:
                base = _feat_dict()[feat]
                s = (
                    [(t, "10.244.0.5:9100", base) for t in range(0, 25)]
                    + [(t, "10.244.0.12:9100", base) for t in range(28, 60)]
                )
            tick_samples[feat] = s

        db.add_pod_bin(self.TS0, "workload-primary-p1", active=1.0, tick_samples=tick_samples)

        row = collect_step(self.TS0, query_fn=db)
        self.assertEqual(row["min_scrape_count_15m"], 57)
        self.assertAlmostEqual(row["cpu_util_percent"], (25 * 30.0 + 32 * 50.0) / 57.0, places=5)

    def test_04_duplicate_observations_do_not_inflate_coverage_above_unique_ticks(self) -> None:
        db = MockPrometheusTSDB()
        tick_samples = {
            feat: (
                [(t, "10.244.0.5:9100", _feat_dict(cpu=30.0)[feat]) for t in range(0, 25)]
                + [(t, "10.244.0.12:9100", _feat_dict(cpu=30.0)[feat]) for t in range(0, 25)]
                + [(t, "10.244.0.13:9100", _feat_dict(cpu=30.0)[feat]) for t in range(0, 25)]
            )
            for feat in FEATURES_6
        }
        db.add_pod_bin(self.TS0, "workload-primary-p1", active=1.0, tick_samples=tick_samples)
        with self.assertRaises(WindowValidationError) as ctx:
            collect_step(self.TS0, query_fn=db)
        self.assertIn("25 unique scrapes < required 50", str(ctx.exception))

        db2 = MockPrometheusTSDB()
        tick_samples_30 = {
            feat: (
                [(t, "10.244.0.5:9100", _feat_dict()[feat]) for t in range(0, 30)]
                + [(t, "10.244.0.12:9100", _feat_dict()[feat]) for t in range(0, 30)]
            )
            for feat in FEATURES_6
        }
        db2.add_pod_bin(self.TS0, "workload-primary-p1", active=1.0, tick_samples=tick_samples_30)
        with self.assertRaises(WindowValidationError) as ctx2:
            collect_step(self.TS0, query_fn=db2)
        self.assertIn("30 unique scrapes < required 50", str(ctx2.exception))

    def test_05_genuine_incomplete_coverage_rejected(self) -> None:
        db = MockPrometheusTSDB()
        db.add_pod_bin(
            self.TS0,
            "workload-primary-p1",
            active=1.0,
            feature_values=_feat_dict(cpu=35.0),
            scrapes_per_feature={f: 49 for f in FEATURES_6},
        )
        with self.assertRaises(WindowValidationError) as ctx:
            collect_step(self.TS0, query_fn=db)
        self.assertIn("49 unique scrapes < required 50", str(ctx.exception))

    def test_06_different_pods_aggregated_independently(self) -> None:
        db = MockPrometheusTSDB()
        p1_ticks = {
            feat: (
                [(t, "10.244.0.5:9100", _feat_dict(cpu=40.0)[feat]) for t in range(0, 60)]
                + [(t, "10.244.0.12:9100", _feat_dict(cpu=40.0)[feat]) for t in range(15, 45)]
            )
            for feat in FEATURES_6
        }
        db.add_pod_bin(self.TS0, "workload-primary-p1", active=1.0, tick_samples=p1_ticks)
        db.add_pod_bin(
            self.TS0,
            "standby-workload-primary-s1",
            active=1.0,
            feature_values=_feat_dict(cpu=20.0),
            scrapes_per_feature={f: 55 for f in FEATURES_6},
        )

        row = collect_step(self.TS0, query_fn=db)
        self.assertEqual(row["included_pod_count"], 2)
        self.assertEqual(row["min_scrape_count_15m"], 55)
        self.assertAlmostEqual(row["cpu_util_percent"], 30.0, places=5)

    def test_07_stage3_1_deactivated_and_replaced_pods_excluded_with_overlapping_exporters(self) -> None:
        db = MockPrometheusTSDB()
        p1_ticks = {
            feat: (
                [(t, "10.244.0.5:9100", _feat_dict(cpu=38.0)[feat]) for t in range(0, 60)]
                + [(t, "10.244.0.12:9100", _feat_dict(cpu=38.0)[feat]) for t in range(50, 60)]
            )
            for feat in FEATURES_6
        }
        db.add_pod_bin(self.TS0, "workload-primary-p1", active=1.0, tick_samples=p1_ticks)
        db.add_pod_bin(
            self.TS0,
            "standby-workload-primary-s1",
            active=None,
            feature_values=_feat_dict(cpu=10.0),
            scrapes_per_feature={f: 35 for f in FEATURES_6},
        )
        db.add_pod_bin(
            self.TS0,
            "workload-primary-old",
            active=None,
            feature_values=_feat_dict(cpu=90.0),
            scrapes_per_feature={f: 25 for f in FEATURES_6},
        )

        row = collect_step(self.TS0, query_fn=db)
        self.assertEqual(row["included_pods"], "workload-primary-p1")
        self.assertAlmostEqual(row["cpu_util_percent"], 38.0, places=5)
        self.assertEqual(row["min_scrape_count_15m"], 60)


class TestStage322RawTimestampAggregation(unittest.TestCase):
    TS0 = 1796904000

    def _add_uniform_pod(
        self,
        db: MockPrometheusTSDB,
        bin_end: int,
        pod: str,
        timestamps: List[float],
        cpu_vals: Optional[List[float]] = None,
        instance: str = "10.244.0.5:9100",
    ) -> None:
        base = _feat_dict()
        ts_samples = {}
        for feat in FEATURES_6:
            if feat == "cpu_util_percent" and cpu_vals is not None:
                ts_samples[feat] = [(t, instance, v) for t, v in zip(timestamps, cpu_vals)]
            else:
                ts_samples[feat] = [(t, instance, base[feat]) for t in timestamps]
        db.add_pod_bin(bin_end, pod, active=1.0, timestamped_samples=ts_samples)

    def test_01_aligned_60_scrapes_plus_prior_bin_boundary_observation(self) -> None:
        db = MockPrometheusTSDB()
        # Prior-bin boundary observation at exact `TS0 - 900` (inclusive in Prom `[15m]`) + 60 aligned scrapes
        prior_ts = float(self.TS0 - 900)
        in_bin_ts = [float(self.TS0 - 900 + 15 * k) for k in range(1, 61)]  # 15s .. 900s (60 scrapes)
        all_ts = [prior_ts] + in_bin_ts
        cpu_vals = [99.0] + [30.0] * 60
        self._add_uniform_pod(db, self.TS0, "workload-primary-p1", all_ts, cpu_vals=cpu_vals)

        row = collect_step(self.TS0, query_fn=db)
        # Strict half-open `(TS0 - 900, TS0]` excludes prior_ts=99.0 -> exact count 60, mean 30.0
        self.assertEqual(row["min_scrape_count_15m"], 60)
        self.assertAlmostEqual(row["cpu_util_percent"], 30.0, places=5)

    def test_02_constant_timestamp_offset(self) -> None:
        db = MockPrometheusTSDB()
        # +7s offset from 15s boundaries: TS0 - 893, TS0 - 878, ..., TS0 - 8 (60 scrapes) + prior at TS0 - 908
        in_bin_ts = [float(self.TS0 - 900 + 7 + 15 * k) for k in range(60)]
        self._add_uniform_pod(db, self.TS0, "workload-primary-p1", in_bin_ts, cpu_vals=[25.0 + k * 0.1 for k in range(60)])

        row = collect_step(self.TS0, query_fn=db)
        self.assertEqual(row["min_scrape_count_15m"], 60)
        self.assertAlmostEqual(row["cpu_util_percent"], sum(25.0 + k * 0.1 for k in range(60)) / 60.0, places=5)

    def test_03_scrape_jitter_preserves_all_60_observations_and_unbiased_mean(self) -> None:
        db = MockPrometheusTSDB()
        # Alternating ±2s jitter around 15s grid: +17s, +28s (11s apart, both in same 15s bucket), +47s, +58s...
        # Range: [TS0 - 883, TS0 - 2], all strictly inside (TS0 - 900, TS0]
        offsets = [+2.0 if k % 2 == 0 else -2.0 for k in range(60)]
        # Keep within (TS0 - 900, TS0]: base grid TS0 - 885 + 15*k
        jittered_ts = [float(self.TS0 - 885 + 15 * k + offsets[k]) for k in range(60)]
        cpu_vals = [10.0 + k * 0.5 for k in range(60)]
        self._add_uniform_pod(db, self.TS0, "workload-primary-p1", jittered_ts, cpu_vals=cpu_vals)

        row = collect_step(self.TS0, query_fn=db)
        # Unlike `[15m:15s]` subquery which drops samples when two jittered scrapes share a bucket, all 60 count!
        self.assertEqual(row["min_scrape_count_15m"], 60)
        self.assertAlmostEqual(row["cpu_util_percent"], sum(cpu_vals) / 60.0, places=5)

    def test_04_one_missed_scrape_exact_count_59_and_unbiased_mean(self) -> None:
        db = MockPrometheusTSDB()
        # Aligned scrapes every 15s, missing index k=2 (t = TS0 - 900 + 45)
        kept_idx = [k for k in range(1, 61) if k != 3]
        ts_list = [float(self.TS0 - 900 + 15 * k) for k in kept_idx]
        cpu_vals = [20.0 if k == 2 else 40.0 for k in kept_idx]
        self._add_uniform_pod(db, self.TS0, "workload-primary-p1", ts_list, cpu_vals=cpu_vals)

        row = collect_step(self.TS0, query_fn=db)
        self.assertEqual(row["min_scrape_count_15m"], 59)
        self.assertAlmostEqual(row["cpu_util_percent"], (20.0 + 58 * 40.0) / 59.0, places=5)

    def test_05_two_consecutive_missed_scrapes_exact_count_58(self) -> None:
        db = MockPrometheusTSDB()
        kept_idx = [k for k in range(1, 61) if k not in (3, 4)]
        ts_list = [float(self.TS0 - 900 + 15 * k) for k in kept_idx]
        cpu_vals = [35.0 for _ in kept_idx]
        self._add_uniform_pod(db, self.TS0, "workload-primary-p1", ts_list, cpu_vals=cpu_vals)

        row = collect_step(self.TS0, query_fn=db)
        self.assertEqual(row["min_scrape_count_15m"], 58)
        self.assertAlmostEqual(row["cpu_util_percent"], 35.0, places=5)

    def test_06_exporter_restart_within_bin_preserves_observations(self) -> None:
        db = MockPrometheusTSDB()
        ts_a = [float(self.TS0 - 900 + 15 * k) for k in range(1, 26)]   # 25 scrapes
        ts_b = [float(self.TS0 - 900 + 15 * k) for k in range(27, 61)]  # 34 scrapes (1 missed during restart)
        self._add_uniform_pod(db, self.TS0, "workload-primary-p1", ts_a, cpu_vals=[20.0] * 25, instance="10.244.0.5:9100")
        self._add_uniform_pod(db, self.TS0, "workload-primary-p1", ts_b, cpu_vals=[50.0] * 34, instance="10.244.0.12:9100")

        row = collect_step(self.TS0, query_fn=db)
        self.assertEqual(row["min_scrape_count_15m"], 59)
        self.assertAlmostEqual(row["cpu_util_percent"], (25 * 20.0 + 34 * 50.0) / 59.0, places=5)

    def test_07_three_overlapping_exporter_instances_with_timestamp_skew(self) -> None:
        db = MockPrometheusTSDB()
        # All 3 instances scrape 60 cycles with +0s, +2.0s, +4.5s skew (span 4.5s <= 7.5s)
        ts_a = [float(self.TS0 - 890 + 15 * k) for k in range(60)]
        ts_b = [t + 2.0 for t in ts_a]
        ts_c = [t + 4.5 for t in ts_a]
        self._add_uniform_pod(db, self.TS0, "workload-primary-p1", ts_a, cpu_vals=[20.0] * 60, instance="10.244.0.5:9100")
        self._add_uniform_pod(db, self.TS0, "workload-primary-p1", ts_b, cpu_vals=[30.0] * 60, instance="10.244.0.12:9100")
        self._add_uniform_pod(db, self.TS0, "workload-primary-p1", ts_c, cpu_vals=[40.0] * 60, instance="10.244.0.13:9100")

        row = collect_step(self.TS0, query_fn=db)
        self.assertEqual(row["min_scrape_count_15m"], 60)
        self.assertAlmostEqual(row["cpu_util_percent"], 30.0, places=5)

        # Half-bin with 3 overlapping instances (3 * 30 = 90 raw samples) still deduplicates to 30 < 50
        db_half = MockPrometheusTSDB()
        self._add_uniform_pod(db_half, self.TS0, "workload-primary-p1", ts_a[:30], cpu_vals=[20.0] * 30, instance="10.244.0.5:9100")
        self._add_uniform_pod(db_half, self.TS0, "workload-primary-p1", ts_b[:30], cpu_vals=[30.0] * 30, instance="10.244.0.12:9100")
        self._add_uniform_pod(db_half, self.TS0, "workload-primary-p1", ts_c[:30], cpu_vals=[40.0] * 30, instance="10.244.0.13:9100")
        with self.assertRaises(WindowValidationError) as ctx:
            collect_step(self.TS0, query_fn=db_half)
        self.assertIn("30 unique scrapes < required 50", str(ctx.exception))

    def test_08_stale_series_and_stale_markers_excluded_cleanly(self) -> None:
        db = MockPrometheusTSDB()
        # inst A scrapes at t0+12s (cpu=100) then emits stale marker at t0+14s
        # inst B scrapes 60 cycles at t0+13s, t0+28s, ... (cpu=20)
        t_start = float(self.TS0 - 900)
        ts_b = [t_start + 13.0 + 15.0 * k for k in range(60)]
        base = _feat_dict()
        ts_samples_a = {
            f: [(t_start + 12.0, "10.244.0.5:9100", 100.0 if f == "cpu_util_percent" else base[f]), (t_start + 14.0, "10.244.0.5:9100", "stale")]
            for f in FEATURES_6
        }
        ts_samples_b = {
            f: [(t, "10.244.0.12:9100", 20.0 if f == "cpu_util_percent" else base[f]) for t in ts_b]
            for f in FEATURES_6
        }
        db.add_pod_bin(self.TS0, "workload-primary-p1", active=1.0, timestamped_samples=ts_samples_a)
        db.add_pod_bin(self.TS0, "workload-primary-p1", active=1.0, timestamped_samples=ts_samples_b)

        row = collect_step(self.TS0, query_fn=db)
        # First observation merges (100+20)/2 = 60, remaining 59 observations are 20.0 (stale NOT carried into 2nd bucket!)
        self.assertEqual(row["min_scrape_count_15m"], 60)
        self.assertAlmostEqual(row["cpu_util_percent"], (60.0 + 59 * 20.0) / 60.0, places=5)

    def test_09_same_instance_observations_never_merged_and_duplicate_ts_rejected(self) -> None:
        samples = [
            RawMetricSample("inst-a", 100.0, 10.0),
            RawMetricSample("inst-a", 103.0, 20.0),  # 3s apart (< 7.5s), same instance -> must NOT merge
            RawMetricSample("inst-a", 106.0, 30.0),
        ]
        dedup = deduplicate_pod_samples(samples, max_span_sec=7.5)
        self.assertEqual(len(dedup), 3)
        self.assertEqual([o.value for o in dedup], [10.0, 20.0, 30.0])

        with self.assertRaises(WindowValidationError):
            deduplicate_pod_samples(
                [RawMetricSample("inst-a", 100.0, 10.0), RawMetricSample("inst-a", 100.0, 15.0)],
                max_span_sec=7.5,
            )

    def test_10_cross_instance_no_transitive_chaining_beyond_7_5_sec(self) -> None:
        # 0s (inst-a), 5s (inst-b), 10s (inst-c): pairwise 5s apart, but total span 10s > 7.5s!
        samples = [
            RawMetricSample("inst-a", 100.0, 10.0),
            RawMetricSample("inst-b", 105.0, 20.0),
            RawMetricSample("inst-c", 110.0, 40.0),
        ]
        dedup = deduplicate_pod_samples(samples, max_span_sec=7.5)
        self.assertEqual(len(dedup), 2)
        self.assertAlmostEqual(dedup[0].value, 15.0, places=6)
        self.assertEqual(dedup[0].instances, ("inst-a", "inst-b"))
        self.assertAlmostEqual(dedup[1].value, 40.0, places=6)
        self.assertEqual(dedup[1].instances, ("inst-c",))

    def test_11_adjacent_bins_never_share_observations(self) -> None:
        ts1 = self.TS0
        ts2 = self.TS0 + 900
        # Scrape at exact boundary `ts1` must appear ONLY in bin 1 `(ts1 - 900, ts1]`, NEVER in bin 2 `(ts1, ts2]`
        samples = [
            RawMetricSample("inst-a", float(ts1 - 15), 10.0),
            RawMetricSample("inst-a", float(ts1), 20.0),
            RawMetricSample("inst-a", float(ts1 + 15), 30.0),
        ]
        bin1 = partition_samples_half_open(samples, bin_end_ts=ts1, interval_sec=900)
        bin2 = partition_samples_half_open(samples, bin_end_ts=ts2, interval_sec=900)
        self.assertEqual([s.timestamp_sec for s in bin1], [float(ts1 - 15), float(ts1)])
        self.assertEqual([s.timestamp_sec for s in bin2], [float(ts1 + 15)])

    def test_12_and_13_missing_feature_or_inventory_fails_closed(self) -> None:
        db_missing_feat = MockPrometheusTSDB()
        feats = _feat_dict()
        del feats["net_in_bps"]
        db_missing_feat.add_pod_bin(self.TS0, "workload-primary-p1", active=1.0, feature_values=feats)
        with self.assertRaises(WindowValidationError):
            collect_step(self.TS0, query_fn=db_missing_feat)

        db_missing_inv = MockPrometheusTSDB()
        db_missing_inv.add_pod_bin(self.TS0, "workload-primary-p1", active=None, feature_values=_feat_dict())
        with self.assertRaises(WindowValidationError):
            collect_step(self.TS0, query_fn=db_missing_inv)

        # Missing `instance` label in malformed Prometheus payload fails closed
        def _bad_missing_instance(endpoint: str, params: Dict[str, str]) -> Dict[str, Any]:
            if "workload_pod_active" in params["query"]:
                return db_missing_inv(endpoint, params)
            return {
                "status": "success",
                "data": {
                    "resultType": "matrix",
                    "result": [
                        {
                            "metric": {"namespace": "lstm-experiments", "pod": "workload-primary-p1", "container": "workload-engine"},
                            "values": [[self.TS0 - 15, "30.0"]],
                        }
                    ],
                },
            }

        with self.assertRaises(WindowValidationError):
            collect_step(self.TS0, query_fn=_bad_missing_instance)


if __name__ == "__main__":
    unittest.main()
