"""Comprehensive unit & integration tests for Module 5 Dynamic Standby Pool Management."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.autoscaler.autoscaler import CustomAutoscaler
from src.autoscaler.config import AutoscalerConfig, OPAConfig, ScalingPolicyConfig, StandbyConfig
from src.autoscaler.controller import ControllerDecisionRecord
from src.autoscaler.k8s_actuator import KubectlAppsV1Actuator
from src.autoscaler.opa_validator import RegoOPAValidator
from src.autoscaler.scaling_policy import ScalingPolicyEngine
from src.autoscaler.standby_manager import (
    KubectlStandbyPodManager,
    StandbyManagerError,
    calculate_required_standby_count,
)


class DynamicStandbyFakeCluster:
    """In-memory mock cluster supporting primary + standby Deployments, Pods, Nodes, and EndpointSlices."""

    def __init__(
        self,
        *,
        primary_replicas: int = 1,
        standby_replicas: int = 1,
        node_cpu_cores: float = 12.0,
        node_mem_mib: float = 6816.76,
        fail_replenish: bool = False,
    ) -> None:
        self.primary_replicas = primary_replicas
        self.standby_replicas = standby_replicas
        self.node_cpu_cores = node_cpu_cores
        self.node_mem_mib = node_mem_mib
        self.fail_replenish = fail_replenish
        self.write_calls: list[list[str]] = []
        self._pod_seq = 0
        self.pods: list[dict] = []
        for idx in range(standby_replicas):
            self._add_standby_pod()

    def _add_standby_pod(self) -> None:
        self._pod_seq += 1
        self.pods.append(
            {
                "name": f"standby-workload-primary-pod{self._pod_seq}",
                "ready": True,
                "phase": "Running",
                "podIP": f"10.244.0.{50 + self._pod_seq}",
                "labels": {
                    "standby-pool": "standby-workload-primary",
                    "standby-target": "workload-primary",
                    "workload-role": "standby",
                    "standby-state": "inactive",
                },
            }
        )

    def __call__(self, cmd: list[str] | tuple[str, ...], _timeout: float) -> subprocess.CompletedProcess[str]:
        args = list(cmd)
        if args[1:3] == ["get", "nodes"]:
            payload = {
                "items": [
                    {
                        "status": {
                            "allocatable": {
                                "cpu": f"{int(self.node_cpu_cores * 1000)}m",
                                "memory": f"{int(self.node_mem_mib)}Mi",
                            }
                        }
                    }
                ]
            }
            return subprocess.CompletedProcess(args, 0, json.dumps(payload), "")

        if args[1:4] == ["get", "deployment", "workload-primary"]:
            payload = {
                "apiVersion": "apps/v1",
                "kind": "Deployment",
                "spec": {"replicas": self.primary_replicas},
                "status": {
                    "replicas": self.primary_replicas,
                    "readyReplicas": self.primary_replicas,
                    "availableReplicas": self.primary_replicas,
                    "updatedReplicas": self.primary_replicas,
                },
            }
            return subprocess.CompletedProcess(args, 0, json.dumps(payload), "")

        if args[1:4] == ["get", "deployment", "standby-workload-primary"]:
            ready_cnt = sum(1 for p in self.pods if p["ready"])
            payload = {
                "apiVersion": "apps/v1",
                "kind": "Deployment",
                "spec": {"replicas": self.standby_replicas},
                "status": {
                    "replicas": len(self.pods),
                    "readyReplicas": ready_cnt,
                    "availableReplicas": ready_cnt,
                },
            }
            return subprocess.CompletedProcess(args, 0, json.dumps(payload), "")

        if args[1:3] == ["get", "pods"]:
            items = [
                {
                    "metadata": {"name": f"workload-primary-{i}", "labels": {"app": "workload-primary"}},
                    "spec": {"containers": [{"resources": {"requests": {"cpu": "800m", "memory": "256Mi"}}}]},
                    "status": {"phase": "Running", "podIP": f"10.244.0.{10 + i}", "conditions": [{"type": "Ready", "status": "True"}]},
                }
                for i in range(self.primary_replicas)
            ] + [
                {
                    "metadata": {"name": p["name"], "labels": dict(p["labels"])},
                    "spec": {"containers": [{"resources": {"requests": {"cpu": "800m", "memory": "256Mi"}}}]},
                    "status": {
                        "phase": p["phase"],
                        "podIP": p["podIP"],
                        "conditions": [{"type": "Ready", "status": "True" if p["ready"] else "False"}],
                    },
                }
                for p in self.pods
            ]
            # Filter if -l standby-pool=... was requested
            if "-l" in args:
                sel = args[args.index("-l") + 1]
                k, v = sel.split("=", 1)
                items = [it for it in items if it["metadata"]["labels"].get(k) == v]
            return subprocess.CompletedProcess(args, 0, json.dumps({"apiVersion": "v1", "items": items}), "")

        if args[1:3] == ["get", "endpointslices"]:
            eps = [
                {
                    "conditions": {"ready": True},
                    "targetRef": {"name": f"workload-primary-{i}"},
                }
                for i in range(self.primary_replicas)
            ] + [
                {
                    "conditions": {"ready": True},
                    "targetRef": {"name": p["name"]},
                }
                for p in self.pods
                if p["labels"].get("app") == "workload-primary" and p["ready"]
            ]
            return subprocess.CompletedProcess(args, 0, json.dumps({"items": [{"endpoints": eps}]}), "")

        if args[1:3] == ["patch", "deployment"]:
            self.write_calls.append(args)
            dep_name = args[3]
            new_rep = int(json.loads(args[args.index("-p") + 1])["spec"]["replicas"])
            if dep_name == "workload-primary":
                self.primary_replicas = new_rep
                return subprocess.CompletedProcess(args, 0, "patched", "")
            if dep_name == "standby-workload-primary":
                if self.fail_replenish and new_rep > self.standby_replicas:
                    return subprocess.CompletedProcess(args, 1, "", "simulated replenish API error")
                self.standby_replicas = new_rep
                while len(self.pods) < new_rep:
                    self._add_standby_pod()
                while len(self.pods) > new_rep:
                    # Remove inactive pods first (matching Kubernetes scale-down)
                    inact_idx = next(
                        (i for i, p in enumerate(self.pods) if p["labels"].get("app") != "workload-primary"),
                        len(self.pods) - 1,
                    )
                    self.pods.pop(inact_idx)
                return subprocess.CompletedProcess(args, 0, "patched", "")

        if args[1:3] == ["label", "pod"]:
            self.write_calls.append(args)
            pod_name = args[3]
            for p in self.pods:
                if p["name"] == pod_name:
                    for tok in args[4:]:
                        if tok.startswith("--"):
                            continue
                        if tok.endswith("-"):
                            p["labels"].pop(tok[:-1], None)
                        elif "=" in tok:
                            k, v = tok.split("=", 1)
                            p["labels"][k] = v
            return subprocess.CompletedProcess(args, 0, f"pod/{pod_name} labeled", "")

        return subprocess.CompletedProcess(args, 1, "", f"Unhandled mock kubectl command: {args}")


def _make_record(
    *,
    decision: str,
    current_replicas: int,
    recommended_replicas: int,
    predicted_cpu: float,
    dry_run: bool = False,
    opa_allowed: bool = True,
    opa_status: str = "OPA_ALLOW",
) -> ControllerDecisionRecord:
    return ControllerDecisionRecord(
        evaluated_at_iso="2026-12-22T13:00:00Z",
        dry_run=dry_run,
        namespace="lstm-experiments",
        deployment_name="workload-primary",
        container="workload-engine",
        telemetry_source="prometheus:test",
        window_start_iso="2026-12-22T10:30:00Z",
        window_end_iso="2026-12-22T13:00:00Z",
        prediction_target_iso="2026-12-22T13:15:00Z",
        model_id="bitbrains_bilstm",
        last_observed_cpu_util_percent=45.0,
        predicted_cpu_util_percent=predicted_cpu,
        target_cpu_util_percent=50.0,
        inference_latency_ms=10.0,
        current_replicas=current_replicas,
        raw_desired_replicas=recommended_replicas,
        recommended_replicas=recommended_replicas,
        decision=decision,
        reason=f"Test {decision}",
        guardrails_triggered="",
        opa_policy_evaluated=True,
        opa_allowed=opa_allowed,
        opa_policy_status=opa_status,
        opa_reason="OPA test result",
        standby_pod_status="PENDING",
        actuation_executed=False,
    )


class TestDynamicStandbyPoolManagement(unittest.TestCase):
    def test_01_active_replica_calculation_and_decisions(self) -> None:
        eng = ScalingPolicyEngine(ScalingPolicyConfig())
        r_hold = eng.recommend(42.0, current_replicas=1, now_epoch=1000.0)
        self.assertEqual(r_hold.decision, "HOLD")
        self.assertEqual(r_hold.recommended_replicas, 1)

        r_up = eng.recommend(75.0, current_replicas=1, now_epoch=1000.0)
        self.assertEqual(r_up.decision, "SCALE_UP")
        self.assertEqual(r_up.recommended_replicas, 2)

        r_down = eng.recommend(20.0, current_replicas=2, now_epoch=2000.0, last_scale_epoch=500.0)
        self.assertEqual(r_down.decision, "SCALE_DOWN")
        self.assertEqual(r_down.recommended_replicas, 1)

    def test_02_dynamic_standby_count_and_resource_shortage(self) -> None:
        pol = ScalingPolicyConfig()
        st = StandbyConfig(warm_replicas=1, max_standby_replicas=4)
        plan_ok = calculate_required_standby_count(
            current_active_replicas=2,
            required_active_replicas=2,
            ready_inactive_standby=0,
            current_active_standby=1,
            predicted_cpu_util_percent=60.0,
            policy_cfg=pol,
            standby_cfg=st,
            available_cpu_cores=4.0,
            available_mem_mib=2048.0,
        )
        self.assertEqual(plan_ok.required_standby_count, 1)
        self.assertEqual(plan_ok.standby_shortage, 0)

        plan_short = calculate_required_standby_count(
            current_active_replicas=2,
            required_active_replicas=2,
            ready_inactive_standby=0,
            current_active_standby=1,
            predicted_cpu_util_percent=60.0,
            policy_cfg=pol,
            standby_cfg=st,
            available_cpu_cores=0.2,
            available_mem_mib=100.0,
        )
        self.assertEqual(plan_short.required_standby_count, 0)
        self.assertEqual(plan_short.standby_shortage, 1)

        plan_max = calculate_required_standby_count(
            current_active_replicas=5,
            required_active_replicas=5,
            ready_inactive_standby=0,
            current_active_standby=1,
            predicted_cpu_util_percent=80.0,
            policy_cfg=pol,
            standby_cfg=st,
            available_cpu_cores=4.0,
            available_mem_mib=2048.0,
        )
        self.assertEqual(plan_max.required_standby_count, 0)

    def test_03_promote_standby_and_replenish_and_prevent_duplicate(self) -> None:
        cluster = DynamicStandbyFakeCluster(primary_replicas=1, standby_replicas=1)
        cfg = AutoscalerConfig(policy=ScalingPolicyConfig(dry_run=False))
        act = KubectlAppsV1Actuator(cfg.kubernetes, runner_fn=cluster, sleep_fn=lambda _s: None)
        sbm = KubectlStandbyPodManager(cfg.standby, runner_fn=cluster, sleep_fn=lambda _s: None)
        ascaler = CustomAutoscaler(cfg, actuator=act, standby_manager=sbm, dry_run=False)

        rec = _make_record(decision="SCALE_UP", current_replicas=1, recommended_replicas=2, predicted_cpu=60.0)
        res = ascaler.execute(rec)
        self.assertEqual(res.standby_action, "STANDBY_ACTIVATE")
        self.assertTrue(res.standby_executed)
        self.assertEqual(res.standby_active_traffic_pods, 1)
        self.assertEqual(res.standby_replenishment_action, "STANDBY_REPLENISH")
        self.assertTrue(res.standby_replenishment_executed)
        self.assertEqual(cluster.standby_replicas, 2)
        # Newly replenished pod must remain isolated (no app=workload-primary)
        inactive_pods = [p for p in cluster.pods if p["labels"].get("standby-state") == "inactive"]
        self.assertEqual(len(inactive_pods), 1)
        self.assertNotIn("app", inactive_pods[0]["labels"])

        # Repeated HOLD cycle must NOT create duplicate standby pods
        calls_before = len(cluster.write_calls)
        rec_hold = _make_record(decision="HOLD", current_replicas=2, recommended_replicas=2, predicted_cpu=42.0)
        res_hold = ascaler.execute(rec_hold)
        self.assertEqual(res_hold.standby_replenishment_action, "STANDBY_REPLENISH_NOOP")
        self.assertFalse(res_hold.standby_replenishment_executed)
        self.assertEqual(len(cluster.write_calls), calls_before)

    def test_04_consecutive_scale_ups_and_cold_scaling_fallback(self) -> None:
        cluster = DynamicStandbyFakeCluster(primary_replicas=1, standby_replicas=1)
        cfg = AutoscalerConfig(policy=ScalingPolicyConfig(dry_run=False))
        act = KubectlAppsV1Actuator(cfg.kubernetes, runner_fn=cluster, sleep_fn=lambda _s: None)
        sbm = KubectlStandbyPodManager(cfg.standby, runner_fn=cluster, sleep_fn=lambda _s: None)
        ascaler = CustomAutoscaler(cfg, actuator=act, standby_manager=sbm, dry_run=False)

        # First scale-up (1 -> 2): promotes standby #1 and replenishes standby #2
        ascaler.execute(_make_record(decision="SCALE_UP", current_replicas=1, recommended_replicas=2, predicted_cpu=60.0))
        # Second scale-up (2 -> 4): promotes replenished standby #2 AND cold-scales primary 1 -> 2
        res2 = ascaler.execute(_make_record(decision="SCALE_UP", current_replicas=2, recommended_replicas=4, predicted_cpu=90.0))
        self.assertEqual(res2.standby_active_traffic_pods, 2)
        self.assertEqual(res2.k8s_resulting_replicas, 2)
        self.assertTrue(res2.actuation_executed)

    def test_05_scale_down_deactivates_standby_first_and_trims_excess(self) -> None:
        cluster = DynamicStandbyFakeCluster(primary_replicas=1, standby_replicas=1)
        cfg = AutoscalerConfig(policy=ScalingPolicyConfig(dry_run=False))
        act = KubectlAppsV1Actuator(cfg.kubernetes, runner_fn=cluster, sleep_fn=lambda _s: None)
        sbm = KubectlStandbyPodManager(cfg.standby, runner_fn=cluster, sleep_fn=lambda _s: None)
        ascaler = CustomAutoscaler(cfg, actuator=act, standby_manager=sbm, dry_run=False)

        ascaler.execute(_make_record(decision="SCALE_UP", current_replicas=1, recommended_replicas=2, predicted_cpu=60.0))
        self.assertEqual(cluster.standby_replicas, 2)

        res_down = ascaler.execute(_make_record(decision="SCALE_DOWN", current_replicas=2, recommended_replicas=1, predicted_cpu=20.0))
        self.assertEqual(res_down.standby_action, "STANDBY_DEACTIVATE")
        self.assertTrue(res_down.standby_executed)
        self.assertEqual(res_down.standby_active_traffic_pods, 0)
        self.assertTrue(res_down.standby_traffic_isolated)
        self.assertEqual(cluster.standby_replicas, 1)

    def test_06_replenishment_failure_preserves_active_promotion(self) -> None:
        cluster = DynamicStandbyFakeCluster(primary_replicas=1, standby_replicas=1, fail_replenish=True)
        cfg = AutoscalerConfig(policy=ScalingPolicyConfig(dry_run=False))
        act = KubectlAppsV1Actuator(cfg.kubernetes, runner_fn=cluster, sleep_fn=lambda _s: None)
        sbm = KubectlStandbyPodManager(cfg.standby, runner_fn=cluster, sleep_fn=lambda _s: None)
        ascaler = CustomAutoscaler(cfg, actuator=act, standby_manager=sbm, dry_run=False)

        res = ascaler.execute(_make_record(decision="SCALE_UP", current_replicas=1, recommended_replicas=2, predicted_cpu=60.0))
        self.assertTrue(res.standby_executed)
        self.assertEqual(res.standby_active_traffic_pods, 1)
        self.assertEqual(res.standby_replenishment_action, "STANDBY_REPLENISH_ERROR")
        self.assertFalse(res.standby_replenishment_executed)

    def test_07_dry_run_prevents_all_mutations_and_opa_deny_blocks(self) -> None:
        cluster = DynamicStandbyFakeCluster(primary_replicas=1, standby_replicas=1)
        cfg = AutoscalerConfig(policy=ScalingPolicyConfig(dry_run=True))
        act = KubectlAppsV1Actuator(cfg.kubernetes, runner_fn=cluster, sleep_fn=lambda _s: None)
        sbm = KubectlStandbyPodManager(cfg.standby, runner_fn=cluster, sleep_fn=lambda _s: None)
        ascaler = CustomAutoscaler(cfg, actuator=act, standby_manager=sbm, dry_run=True)

        res_dry = ascaler.execute(_make_record(decision="SCALE_UP", current_replicas=1, recommended_replicas=2, predicted_cpu=60.0, dry_run=True))
        self.assertFalse(res_dry.actuation_executed)
        self.assertFalse(res_dry.standby_executed)
        self.assertFalse(res_dry.standby_replenishment_executed)
        self.assertEqual(len(cluster.write_calls), 0)

        res_deny = ascaler.execute(
            _make_record(
                decision="SCALE_UP",
                current_replicas=1,
                recommended_replicas=2,
                predicted_cpu=40.0,
                dry_run=False,
                opa_allowed=False,
                opa_status="OPA_DENY",
            )
        )
        self.assertEqual(res_deny.execution_status, "REJECTED_OPA_DENY")
        self.assertEqual(len(cluster.write_calls), 0)

    def test_08_opa_rego_validates_standby_payload_allow_and_deny(self) -> None:
        validator = RegoOPAValidator(OPAConfig(), ScalingPolicyConfig())
        base_rec = {
            "namespace": "lstm-experiments",
            "deployment_name": "workload-primary",
            "decision": "SCALE_UP",
            "current_replicas": 1,
            "raw_desired_replicas": 2,
            "recommended_replicas": 2,
            "predicted_cpu_util_percent": 60.0,
            "target_cpu_util_percent": 50.0,
            "scale_up_threshold_percent": 50.0,
            "scale_down_threshold_percent": 35.0,
            "min_replicas": 1,
            "max_replicas": 5,
            "cooldown_seconds": 900,
            "now_epoch": 2000.0,
            "last_scale_epoch": None,
            "dry_run": True,
        }
        base_res = {
            "per_replica_cpu_request_cores": 0.8,
            "per_replica_mem_request_mib": 256.0,
            "node_allocatable_cpu_cores": 12.0,
            "node_allocatable_mem_mib": 6816.76,
            "max_cluster_cpu_utilization_fraction": 0.80,
            "max_cluster_mem_utilization_fraction": 0.80,
        }
        allow_res = validator.validate_raw_payload(
            {
                "recommendation": base_rec,
                "resources": base_res,
                "standby": {"required_standby_count": 1, "max_standby_replicas": 4},
            }
        )
        self.assertTrue(allow_res.allowed)

        deny_res = validator.validate_raw_payload(
            {
                "recommendation": base_rec,
                "resources": base_res,
                "standby": {"required_standby_count": 6, "max_standby_replicas": 4},
            }
        )
        self.assertFalse(deny_res.allowed)
        self.assertEqual(deny_res.status, "OPA_DENY")


if __name__ == "__main__":
    unittest.main()
