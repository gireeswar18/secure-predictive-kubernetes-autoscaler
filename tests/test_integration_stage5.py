"""Integration tests for Stage 5 Complete Predictive Autoscaling System."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.autoscaler.autoscaler import CustomAutoscaler
from src.autoscaler.config import AutoscalerConfig, FEATURES_6, KubernetesConfig, ScalingPolicyConfig, StandbyConfig
from src.autoscaler.controller import PredictiveAutoscalerController
from src.autoscaler.experiment_runner import check_experiment_readiness, run_experiment_cycle
from src.autoscaler.k8s_actuator import KubectlAppsV1Actuator
from src.autoscaler.prom_window_fetcher import PromWindowFetcher
from src.autoscaler.standby_manager import KubectlStandbyPodManager


class FullMockKubernetesCluster:
    """Mock simulating primary Deployment, standby Deployment, Pods, and EndpointSlices."""

    def __init__(self, primary_replicas: int = 1, standby_replicas: int = 1) -> None:
        self.primary_replicas = primary_replicas
        self.standby_replicas = standby_replicas
        self.primary_pods = [
            {
                "name": f"workload-primary-59dff7c796-p{i}",
                "ip": f"10.244.0.{10 + i}",
                "ready": True,
                "phase": "Running",
                "labels": {"app": "workload-primary"},
            }
            for i in range(primary_replicas)
        ]
        self.standby_pods = [
            {
                "name": f"standby-workload-primary-abc00-s{i}",
                "ip": f"10.244.0.{60 + i}",
                "ready": True,
                "phase": "Running",
                "labels": {
                    "standby-pool": "standby-workload-primary",
                    "standby-target": "workload-primary",
                    "workload-role": "standby",
                    "standby-state": "inactive",
                },
            }
            for i in range(standby_replicas)
        ]

    def __call__(self, cmd: list[str] | tuple[str, ...], timeout: float) -> subprocess.CompletedProcess[str]:
        args = list(cmd)
        if len(args) >= 4 and args[1] == "get" and args[2] == "deployment":
            dep = args[3]
            if dep == "workload-primary":
                r = len(self.primary_pods)
                return subprocess.CompletedProcess(
                    args, 0, json.dumps({"spec": {"replicas": self.primary_replicas}, "status": {"replicas": r, "readyReplicas": r, "availableReplicas": r}}), ""
                )
            if dep == "standby-workload-primary":
                r = len(self.standby_pods)
                return subprocess.CompletedProcess(
                    args, 0, json.dumps({"spec": {"replicas": self.standby_replicas}, "status": {"replicas": r, "readyReplicas": r, "availableReplicas": r}}), ""
                )

        if len(args) >= 3 and args[1] == "get" and args[2] == "pods":
            items = [
                {
                    "metadata": {"name": p["name"], "labels": dict(p["labels"])},
                    "status": {
                        "phase": p["phase"],
                        "podIP": p["ip"],
                        "conditions": [{"type": "Ready", "status": "True" if p["ready"] else "False"}],
                    },
                }
                for p in self.standby_pods
            ]
            return subprocess.CompletedProcess(args, 0, json.dumps({"items": items}), "")

        if len(args) >= 3 and args[1] == "get" and args[2] == "endpointslice":
            active = [p for p in (self.primary_pods + self.standby_pods) if p["labels"].get("app") == "workload-primary" and p["ready"]]
            endpoints = [
                {
                    "addresses": [p["ip"]],
                    "conditions": {"ready": True, "serving": True},
                    "targetRef": {"kind": "Pod", "name": p["name"]},
                }
                for p in active
            ]
            return subprocess.CompletedProcess(args, 0, json.dumps({"items": [{"endpoints": endpoints}]}), "")

        if len(args) >= 4 and args[1] == "patch" and args[2] == "deployment":
            dep = args[3]
            new_rep = int(json.loads(args[args.index("-p") + 1])["spec"]["replicas"])
            if dep == "workload-primary":
                self.primary_replicas = new_rep
                while len(self.primary_pods) < new_rep:
                    idx = len(self.primary_pods)
                    self.primary_pods.append(
                        {
                            "name": f"workload-primary-59dff7c796-p{idx}",
                            "ip": f"10.244.0.{10 + idx}",
                            "ready": True,
                            "phase": "Running",
                            "labels": {"app": "workload-primary"},
                        }
                    )
                self.primary_pods = self.primary_pods[:new_rep]
            return subprocess.CompletedProcess(args, 0, "patched", "")

        if len(args) >= 4 and args[1] == "label" and args[2] == "pod":
            pod_name = args[3]
            pod = next((p for p in self.standby_pods if p["name"] == pod_name), None)
            if pod is None:
                return subprocess.CompletedProcess(args, 1, "", "pod not found")
            for tok in args[4:]:
                if tok in ("-n", "lstm-experiments", "--overwrite"):
                    continue
                if tok.endswith("-"):
                    pod["labels"].pop(tok[:-1], None)
                elif "=" in tok:
                    k, v = tok.split("=", 1)
                    pod["labels"][k] = v
            return subprocess.CompletedProcess(args, 0, "labeled", "")

        return subprocess.CompletedProcess(args, 1, "", f"Unexpected cmd: {args}")


def _make_mock_prom(cpu_val: float = 30.0):
    metric_labels = {
        "namespace": "lstm-experiments",
        "pod": "workload-primary-59dff7c796-77xcq",
        "container": "workload-engine",
    }
    raw_labels = {**metric_labels, "instance": "10.244.0.5:9100"}

    def _feat_val(q: str) -> str:
        if q.startswith("cpu_util_percent"):
            return f"{cpu_val}"
        if q.startswith("mem_util_percent"):
            return "25.0"
        return "500000.0"

    def query_fn(endpoint: str, params: dict) -> dict:
        q = params["query"]
        if endpoint == "query":
            t_eval = int(params["time"])
            if "workload_pod_active" in q:
                return {"status": "success", "data": {"result": [{"metric": metric_labels, "value": [t_eval, "1"]}]}}
            m = re.search(r"\[(\d+)m\]", q)
            win_sec = int(m.group(1)) * 60 if m else 900
            n_bins = max(1, win_sec // 900)
            start_bin = t_eval - (n_bins - 1) * 900
            val = _feat_val(q)
            samples = []
            for b in range(n_bins):
                b_end = start_bin + b * 900
                for k in range(60):
                    samples.append([b_end - 885 + k * 15, val])
            return {"status": "success", "data": {"result": [{"metric": raw_labels, "values": samples}]}}

        start = int(params["start"])
        end = int(params["end"])
        ts_list = list(range(start, end + 1, 900))
        return {"status": "success", "data": {"result": [{"metric": metric_labels, "values": [[t, "1"] for t in ts_list]}]}}
    return query_fn


class TestStage5Integration(unittest.TestCase):
    def test_prometheus_config_uses_inventory_and_excludes_inactive_standby_via_labels(self) -> None:
        cfg = AutoscalerConfig()
        self.assertIsNone(cfg.prometheus.pod_regex)
        self.assertEqual(cfg.prometheus.active_pod_metric, "workload_pod_active")

        src_dir = ROOT / "src"
        if str(src_dir) not in sys.path:
            sys.path.insert(0, str(src_dir))
        from k8s_exporter.config import ExporterConfig
        from k8s_exporter.pod_selector import is_active_workload_pod

        exp_cfg = ExporterConfig()
        base_spec = {"nodeName": "minikube", "containers": [{"name": "workload-engine"}]}
        ready_status = {"phase": "Running", "conditions": [{"type": "Ready", "status": "True"}]}

        self.assertTrue(
            is_active_workload_pod(
                {"metadata": {"namespace": "lstm-experiments", "name": "workload-primary-59dff7c796-77xcq", "labels": {"app": "workload-primary"}}, "spec": base_spec, "status": ready_status},
                exp_cfg,
            )
        )
        self.assertTrue(
            is_active_workload_pod(
                {"metadata": {"namespace": "lstm-experiments", "name": "standby-workload-primary-78ab12cd-xyz12", "labels": {"app": "workload-primary", "standby-pool": "standby-workload-primary", "workload-role": "standby", "standby-state": "active"}}, "spec": base_spec, "status": ready_status},
                exp_cfg,
            )
        )
        self.assertFalse(
            is_active_workload_pod(
                {"metadata": {"namespace": "lstm-experiments", "name": "standby-workload-primary-78ab12cd-xyz12", "labels": {"standby-pool": "standby-workload-primary", "workload-role": "standby", "standby-state": "inactive"}}, "spec": base_spec, "status": ready_status},
                exp_cfg,
            )
        )
        self.assertFalse(
            is_active_workload_pod(
                {"metadata": {"namespace": "lstm-experiments", "name": "workload-secondary-675d557574-pnfss", "labels": {"app": "workload-secondary"}}, "spec": base_spec, "status": ready_status},
                exp_cfg,
            )
        )

    def test_standby_first_activation_cold_scaling_and_safe_deactivation(self) -> None:
        cluster = FullMockKubernetesCluster(primary_replicas=1, standby_replicas=1)
        cfg = replace(
            AutoscalerConfig(),
            policy=ScalingPolicyConfig(dry_run=False),
            kubernetes=KubernetesConfig(verify_attempts=3, verify_poll_interval_sec=0.0),
            standby=StandbyConfig(readiness_attempts=3, readiness_poll_interval_sec=0.0),
        )
        actuator = KubectlAppsV1Actuator(cfg.kubernetes, runner_fn=cluster, sleep_fn=lambda _: None)
        sbm = KubectlStandbyPodManager(cfg.standby, runner_fn=cluster, sleep_fn=lambda _: None)
        ctrl = PredictiveAutoscalerController(cfg)
        autoscaler = CustomAutoscaler(cfg, actuator=actuator, standby_manager=sbm, dry_run=False)

        # Initial endpoint count = 1 (standby is excluded while inactive)
        self.assertEqual(len(actuator.get_service_endpoints("lstm-experiments", "workload-primary")), 1)

        # Step A: Scale up 1 -> 2 (72% CPU): prefers standby activation first, workload-primary stays at 1
        rec_a = ctrl.policy_engine.recommend(72.0, current_replicas=1, now_epoch=1797000000.0)
        self.assertEqual(rec_a.recommended_replicas, 2)
        pred_dummy = ctrl.predictor.predict(
            PromWindowFetcher(cfg.prometheus, query_fn=_make_mock_prom(30.0)).fetch_latest_window(1797000000)
        )
        pred_a = replace(pred_dummy, predicted_cpu_util_percent=72.0)
        opa_a = ctrl.opa_validator.validate(rec_a, pred_a, "lstm-experiments", "workload-primary", 1797000000.0)
        self.assertTrue(opa_a.allowed)

        from src.autoscaler.controller import ControllerDecisionRecord
        ctrl_rec_a = ControllerDecisionRecord(
            "2026-12-11T13:15:00Z", False, "lstm-experiments", "workload-primary", "workload-engine",
            "test", pred_dummy.window_start_iso, pred_dummy.window_end_iso, pred_dummy.target_iso,
            pred_dummy.model_id, 65.0, 72.0, 50.0, 4.0, 1, rec_a.raw_desired_replicas, rec_a.recommended_replicas,
            rec_a.decision, rec_a.reason, "none", opa_a.policy_evaluated, opa_a.allowed, opa_a.status, opa_a.reason,
            "PENDING_STANDBY_STAGE", False,
        )
        res_a = autoscaler.execute(ctrl_rec_a, opa_a)
        self.assertEqual(res_a.k8s_resulting_replicas, 1)  # no cold replica needed
        self.assertEqual(res_a.standby_pod_status, "ACTIVE")
        self.assertEqual(res_a.standby_active_traffic_pods, 1)
        self.assertEqual(len(actuator.get_service_endpoints("lstm-experiments", "workload-primary")), 2)

        # Step B: Scale up 2 -> 3 (70% CPU, standby exhausted -> triggers cold scaling 1 -> 2 on primary)
        rec_b = ctrl.policy_engine.recommend(70.0, current_replicas=2, now_epoch=1797001000.0)
        self.assertEqual(rec_b.recommended_replicas, 3)
        pred_b = replace(pred_dummy, predicted_cpu_util_percent=70.0)
        opa_b = ctrl.opa_validator.validate(rec_b, pred_b, "lstm-experiments", "workload-primary", 1797001000.0)
        ctrl_rec_b = replace(
            ctrl_rec_a,
            current_replicas=2,
            raw_desired_replicas=rec_b.raw_desired_replicas,
            recommended_replicas=3,
            predicted_cpu_util_percent=70.0,
            decision=rec_b.decision,
            opa_allowed=opa_b.allowed,
            opa_policy_status=opa_b.status,
        )
        res_b = autoscaler.execute(ctrl_rec_b, opa_b)
        self.assertEqual(res_b.execution_action, "SCALE_UP")
        self.assertEqual(res_b.k8s_resulting_replicas, 2)  # 2 primary + 1 active standby = 3 total
        self.assertEqual(res_b.standby_active_traffic_pods, 1)
        self.assertEqual(len(actuator.get_service_endpoints("lstm-experiments", "workload-primary")), 3)

        # Step C: Scale down 3 -> 1 (15% CPU): deactivates standby first AND scales primary 2 -> 1
        rec_c = ctrl.policy_engine.recommend(15.0, current_replicas=3, now_epoch=1797002000.0)
        self.assertEqual(rec_c.recommended_replicas, 1)
        pred_c = replace(pred_dummy, predicted_cpu_util_percent=15.0)
        opa_c = ctrl.opa_validator.validate(rec_c, pred_c, "lstm-experiments", "workload-primary", 1797002000.0)
        ctrl_rec_c = replace(
            ctrl_rec_a,
            current_replicas=3,
            raw_desired_replicas=rec_c.raw_desired_replicas,
            recommended_replicas=1,
            predicted_cpu_util_percent=15.0,
            decision=rec_c.decision,
            opa_allowed=opa_c.allowed,
            opa_policy_status=opa_c.status,
        )
        res_c = autoscaler.execute(ctrl_rec_c, opa_c)
        self.assertEqual(res_c.execution_action, "SCALE_DOWN")
        self.assertEqual(res_c.k8s_resulting_replicas, 1)
        self.assertEqual(res_c.standby_pod_status, "INACTIVE")
        self.assertEqual(res_c.standby_active_traffic_pods, 0)
        self.assertTrue(res_c.standby_traffic_isolated)
        self.assertEqual(len(actuator.get_service_endpoints("lstm-experiments", "workload-primary")), 1)

    def test_experiment_readiness_and_cycle_logging(self) -> None:
        cluster = FullMockKubernetesCluster(primary_replicas=1, standby_replicas=1)
        cfg = replace(
            AutoscalerConfig(),
            kubernetes=KubernetesConfig(verify_attempts=2, verify_poll_interval_sec=0.0),
            standby=StandbyConfig(readiness_attempts=2, readiness_poll_interval_sec=0.0),
        )
        fetcher = PromWindowFetcher(cfg.prometheus, query_fn=_make_mock_prom(31.5))
        ctrl = PredictiveAutoscalerController(cfg, fetcher=fetcher)
        actuator = KubectlAppsV1Actuator(cfg.kubernetes, runner_fn=cluster, sleep_fn=lambda _: None)
        sbm = KubectlStandbyPodManager(cfg.standby, runner_fn=cluster, sleep_fn=lambda _: None)

        report = check_experiment_readiness(cfg=cfg, controller=ctrl, actuator=actuator, standby_manager=sbm)
        self.assertTrue(report.ready_for_experiment)
        self.assertTrue(report.prometheus_ok)
        self.assertTrue(report.opa_ok)
        self.assertEqual(report.min_scrape_count_observed, 60)
        self.assertTrue(report.standby_traffic_isolated)
        self.assertEqual(report.service_endpoint_count, 1)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ascaler = CustomAutoscaler(cfg, actuator=actuator, standby_manager=sbm, dry_run=True)
            row = run_experiment_cycle(
                cfg=replace(cfg, decision_log_dir=tmp),
                dry_run=True,
                end_ts=1797000000,
                state_path=tmp / "state.json",
                events_csv_path=tmp / "events.csv",
                controller=ctrl,
                autoscaler=ascaler,
                now_epoch=1797000000.0,
            )
            self.assertEqual(row["cycle_index"], 1)
            self.assertAlmostEqual(row["actual_cpu_util_percent"], 31.5, places=3)
            self.assertEqual(row["opa_policy_status"], "OPA_ALLOW")
            self.assertTrue((tmp / "state.json").exists())
            self.assertTrue((tmp / "events.csv").exists())


if __name__ == "__main__":
    unittest.main()
