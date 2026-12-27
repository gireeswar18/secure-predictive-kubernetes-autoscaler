"""Unit and integration tests for Stage 4 Standby Pod Management."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.autoscaler.autoscaler import CustomAutoscaler, run_stage4_pipeline
from src.autoscaler.config import AutoscalerConfig, ScalingPolicyConfig, StandbyConfig
from src.autoscaler.controller import ControllerDecisionRecord, PredictiveAutoscalerController
from src.autoscaler.k8s_actuator import KubectlAppsV1Actuator
from src.autoscaler.opa_validator import OPAPolicyValidationResult
from src.autoscaler.standby_manager import KubectlStandbyPodManager, StandbyManagerError


class FakeStandbyClusterRunner:
    """In-memory mock for primary Deployment + standby Deployment + standby Pods."""

    def __init__(
        self,
        primary_replicas: int = 1,
        standby_replicas: int = 1,
        standby_ready: bool = True,
        standby_active: bool = False,
        standby_deployed: bool = True,
    ) -> None:
        self.primary_replicas = primary_replicas
        self.standby_replicas = standby_replicas
        self.standby_deployed = standby_deployed
        self.pods: list[dict] = []
        if standby_deployed:
            for idx in range(standby_replicas):
                labels = {
                    "standby-pool": "standby-workload-primary",
                    "standby-target": "workload-primary",
                    "workload-role": "standby",
                    "standby-state": "active" if standby_active else "inactive",
                }
                if standby_active:
                    labels["app"] = "workload-primary"
                self.pods.append(
                    {
                        "name": f"standby-workload-primary-abc{idx}",
                        "ready": standby_ready,
                        "phase": "Running" if standby_ready else "Pending",
                        "labels": labels,
                        "podIP": f"10.244.0.{50 + idx}",
                    }
                )
        self.write_calls: list[list[str]] = []

    def __call__(self, cmd: list[str] | tuple[str, ...], timeout: float) -> subprocess.CompletedProcess[str]:
        args = list(cmd)
        if len(args) >= 4 and args[1] == "get" and args[2] == "deployment":
            dep_name = args[3]
            if dep_name == "workload-primary":
                payload = {
                    "apiVersion": "apps/v1",
                    "kind": "Deployment",
                    "spec": {"replicas": self.primary_replicas},
                    "status": {
                        "replicas": self.primary_replicas,
                        "readyReplicas": self.primary_replicas,
                        "availableReplicas": self.primary_replicas,
                    },
                }
                return subprocess.CompletedProcess(args, 0, json.dumps(payload), "")
            if dep_name == "standby-workload-primary":
                if not self.standby_deployed:
                    return subprocess.CompletedProcess(
                        args, 1, "", 'Error from server (NotFound): deployments.apps "standby-workload-primary" not found'
                    )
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

        if len(args) >= 3 and args[1] == "get" and args[2] == "pods":
            items = [
                {
                    "metadata": {"name": p["name"], "labels": dict(p["labels"])},
                    "status": {
                        "phase": p["phase"],
                        "podIP": p["podIP"],
                        "conditions": [{"type": "Ready", "status": "True" if p["ready"] else "False"}],
                    },
                }
                for p in self.pods
            ]
            return subprocess.CompletedProcess(args, 0, json.dumps({"apiVersion": "v1", "items": items}), "")

        if len(args) >= 4 and args[1] == "patch" and args[2] == "deployment":
            self.write_calls.append(args)
            dep_name = args[3]
            patch_obj = json.loads(args[args.index("-p") + 1])
            new_rep = int(patch_obj["spec"]["replicas"])
            if dep_name == "workload-primary":
                self.primary_replicas = new_rep
            elif dep_name == "workload-primary-standby":
                self.standby_replicas = new_rep
                while len(self.pods) < new_rep:
                    idx = len(self.pods)
                    self.pods.append(
                        {
                            "name": f"workload-primary-standby-abc{idx}",
                            "ready": True,
                            "phase": "Running",
                            "labels": {
                                "standby-pool": "workload-primary-standby",
                                "standby-target": "workload-primary",
                                "workload-role": "standby",
                                "standby-state": "inactive",
                            },
                            "podIP": f"10.244.0.{50 + idx}",
                        }
                    )
                self.pods = self.pods[:new_rep]
            return subprocess.CompletedProcess(args, 0, "patched", "")

        if len(args) >= 4 and args[1] == "label" and args[2] == "pod":
            self.write_calls.append(args)
            pod_name = args[3]
            pod = next((p for p in self.pods if p["name"] == pod_name), None)
            if pod is None:
                return subprocess.CompletedProcess(args, 1, "", f"pods {pod_name!r} not found")
            for tok in args[4:]:
                if tok in ("-n", "lstm-experiments", "--overwrite"):
                    continue
                if tok.endswith("-"):
                    pod["labels"].pop(tok[:-1], None)
                elif "=" in tok:
                    k, v = tok.split("=", 1)
                    pod["labels"][k] = v
            return subprocess.CompletedProcess(args, 0, f"pod/{pod_name} labeled", "")

        return subprocess.CompletedProcess(args, 1, "", f"Unsupported command: {args}")


def _decision_record(
    decision: str = "SCALE_UP",
    current_replicas: int = 1,
    recommended_replicas: int = 2,
    predicted_cpu: float = 72.0,
    dry_run: bool = True,
    opa_allowed: bool | None = True,
    opa_status: str = "OPA_ALLOW",
) -> ControllerDecisionRecord:
    return ControllerDecisionRecord(
        evaluated_at_iso="2026-12-11T13:00:00Z",
        dry_run=dry_run,
        namespace="lstm-experiments",
        deployment_name="workload-primary",
        container="workload-engine",
        telemetry_source="unit_test",
        window_start_iso="2026-12-10T12:00:00Z",
        window_end_iso="2026-12-10T14:15:00Z",
        prediction_target_iso="2026-12-10T14:30:00Z",
        model_id="bitbrains_unidirectional_lstm",
        last_observed_cpu_util_percent=60.0,
        predicted_cpu_util_percent=predicted_cpu,
        target_cpu_util_percent=50.0,
        inference_latency_ms=4.0,
        current_replicas=current_replicas,
        raw_desired_replicas=recommended_replicas,
        recommended_replicas=recommended_replicas,
        decision=decision,
        reason="stage 4 test",
        guardrails_triggered="none",
        opa_policy_evaluated=(opa_allowed is not None),
        opa_allowed=opa_allowed,
        opa_policy_status=opa_status,
        opa_reason="test",
        standby_pod_status="PENDING_STANDBY_STAGE",
        actuation_executed=False,
    )


class TestStandbyPodStage4(unittest.TestCase):
    def test_standby_manifest_traffic_isolation_and_probes(self) -> None:
        manifest_path = ROOT / "k8s" / "standby" / "standby-workload-primary-deployment.yaml"
        raw = manifest_path.read_text(encoding="utf-8")

        self.assertIn("kind: Deployment", raw)
        self.assertIn("name: standby-workload-primary", raw)
        self.assertIn("namespace: lstm-experiments", raw)
        self.assertIn("standby-pool: standby-workload-primary", raw)
        self.assertIn("standby-state: inactive", raw)
        # Crucial: inactive standby template MUST NOT carry Service/workload-primary selector `app: workload-primary`
        self.assertNotIn("app: workload-primary\n", raw)
        self.assertNotIn("app: workload-primary\r\n", raw)
        self.assertIn("image: lstm-workload-generator:latest", raw)
        self.assertIn("path: /healthz", raw)
        self.assertIn("readinessProbe:", raw)
        self.assertIn("livenessProbe:", raw)
        self.assertIn("cpu: 800m", raw)
        self.assertIn("memory: 256Mi", raw)

    def test_inactive_standby_pods_are_isolated_from_service_traffic(self) -> None:
        runner = FakeStandbyClusterRunner(standby_replicas=1, standby_ready=True, standby_active=False)
        mgr = KubectlStandbyPodManager(StandbyConfig(), runner_fn=runner, sleep_fn=lambda _: None)

        pool = mgr.get_standby_status()
        self.assertTrue(pool.deployment_deployed)
        self.assertEqual(pool.lifecycle_state, "INACTIVE_WARM")
        self.assertEqual(pool.ready_replicas, 1)
        self.assertEqual(len(pool.active_traffic_pods), 0)
        self.assertEqual(len(pool.inactive_warm_pods), 1)
        self.assertFalse(pool.pods[0].receives_primary_traffic("app", "workload-primary"))

    def test_opa_deny_and_error_block_standby_activation(self) -> None:
        runner = FakeStandbyClusterRunner(standby_replicas=1, standby_ready=True, standby_active=False)
        mgr = KubectlStandbyPodManager(StandbyConfig(), runner_fn=runner, sleep_fn=lambda _: None)

        res_deny = mgr.activate(1, opa_allowed=False, opa_policy_status="OPA_DENY", dry_run=False)
        self.assertFalse(res_deny.executed)
        self.assertEqual(res_deny.status, "BLOCKED_OPA")
        self.assertTrue(res_deny.traffic_isolated)
        self.assertEqual(len(runner.write_calls), 0)

        res_err = mgr.activate(1, opa_allowed=False, opa_policy_status="OPA_ERROR", dry_run=False)
        self.assertFalse(res_err.executed)
        self.assertEqual(res_err.status, "BLOCKED_OPA")
        self.assertEqual(len(runner.write_calls), 0)

    def test_unready_standby_pods_are_never_promoted_to_service_traffic(self) -> None:
        runner = FakeStandbyClusterRunner(standby_replicas=1, standby_ready=False, standby_active=False)
        cfg = StandbyConfig(readiness_attempts=2, readiness_poll_interval_sec=0.0)
        mgr = KubectlStandbyPodManager(cfg, runner_fn=runner, sleep_fn=lambda _: None)

        res = mgr.activate(desired_active_pods=1, opa_allowed=True, opa_policy_status="OPA_ALLOW", dry_run=False)
        self.assertFalse(res.executed)
        self.assertFalse(res.verified_ready)
        self.assertTrue(res.traffic_isolated)
        self.assertEqual(res.status, "ACTIVATION_WAITING_READY")
        self.assertEqual(res.active_traffic_pods, 0)
        self.assertEqual(len(runner.write_calls), 0)  # never labeled unready pods

    def test_mocked_live_activation_safe_deactivation_and_reactivation(self) -> None:
        runner = FakeStandbyClusterRunner(standby_replicas=1, standby_ready=True, standby_active=False)
        cfg = StandbyConfig(readiness_attempts=2, readiness_poll_interval_sec=0.0)
        mgr = KubectlStandbyPodManager(cfg, runner_fn=runner, sleep_fn=lambda _: None)

        # 1. Activate warm ready standby pod after OPA_ALLOW
        act = mgr.activate(desired_active_pods=1, opa_allowed=True, opa_policy_status="OPA_ALLOW", dry_run=False)
        self.assertTrue(act.executed)
        self.assertEqual(act.status, "ACTIVE")
        self.assertEqual(act.previous_state, "INACTIVE_WARM")
        self.assertEqual(act.new_state, "ACTIVE")
        self.assertEqual(act.active_traffic_pods, 1)
        self.assertTrue(act.verified_ready)
        self.assertFalse(act.traffic_isolated)

        # 2. Safe deactivation isolates pod before scaling down
        deact = mgr.deactivate(opa_allowed=True, opa_policy_status="OPA_ALLOW", dry_run=False)
        self.assertTrue(deact.executed)
        self.assertEqual(deact.status, "INACTIVE")
        self.assertEqual(deact.previous_state, "ACTIVE")
        self.assertEqual(deact.new_state, "INACTIVE_WARM")
        self.assertEqual(deact.active_traffic_pods, 0)
        self.assertTrue(deact.traffic_isolated)

        # 3. Safe reactivation promotes pod again cleanly
        react = mgr.activate(desired_active_pods=1, opa_allowed=True, opa_policy_status="OPA_ALLOW", dry_run=False)
        self.assertTrue(react.executed)
        self.assertEqual(react.status, "ACTIVE")
        self.assertEqual(react.active_traffic_pods, 1)

    def test_custom_autoscaler_dry_run_activation_and_deactivation_coordination(self) -> None:
        runner = FakeStandbyClusterRunner(primary_replicas=1, standby_replicas=1, standby_ready=True, standby_active=False)
        cfg = AutoscalerConfig(standby=StandbyConfig(readiness_attempts=2, readiness_poll_interval_sec=0.0))
        actuator = KubectlAppsV1Actuator(cfg.kubernetes, runner_fn=runner, sleep_fn=lambda _: None)
        mgr = KubectlStandbyPodManager(cfg.standby, runner_fn=runner, sleep_fn=lambda _: None)
        autoscaler = CustomAutoscaler(cfg, actuator=actuator, standby_manager=mgr, dry_run=True)

        # 1. Dry-run standby-first activation on OPA-approved SCALE_UP (1 -> 2 activates warm standby, 0 cold replicas)
        up_res = autoscaler.execute(_decision_record("SCALE_UP", 1, 2, 72.0, dry_run=True, opa_allowed=True))
        self.assertTrue(up_res.dry_run)
        self.assertFalse(up_res.actuation_executed)
        self.assertFalse(up_res.standby_executed)
        self.assertEqual(up_res.execution_action, "DRY_RUN_NOOP")
        self.assertEqual(up_res.standby_pod_status, "DRY_RUN_ACTIVATION_PLANNED")
        self.assertEqual(up_res.standby_new_state, "DRY_RUN_ACTIVE_PLANNED")
        self.assertEqual(len(runner.write_calls), 0)

        # 2. Dry-run deactivation on OPA-approved SCALE_DOWN (1 primary + 1 active standby -> 1 primary)
        runner_active = FakeStandbyClusterRunner(primary_replicas=1, standby_replicas=1, standby_ready=True, standby_active=True)
        act_2 = KubectlAppsV1Actuator(cfg.kubernetes, runner_fn=runner_active, sleep_fn=lambda _: None)
        mgr_2 = KubectlStandbyPodManager(cfg.standby, runner_fn=runner_active, sleep_fn=lambda _: None)
        ascaler_2 = CustomAutoscaler(cfg, actuator=act_2, standby_manager=mgr_2, dry_run=True)

        down_res = ascaler_2.execute(_decision_record("SCALE_DOWN", 2, 1, 20.0, dry_run=True, opa_allowed=True))
        self.assertTrue(down_res.dry_run)
        self.assertFalse(down_res.standby_executed)
        self.assertEqual(down_res.execution_action, "DRY_RUN_NOOP")
        self.assertEqual(down_res.standby_pod_status, "DRY_RUN_DEACTIVATION_PLANNED")
        self.assertEqual(down_res.standby_previous_state, "ACTIVE")
        self.assertEqual(down_res.standby_new_state, "DRY_RUN_INACTIVE_PLANNED")
        self.assertEqual(len(runner_active.write_calls), 0)

        # 3. OPA DENY prevents both scaling and standby activation
        deny_res = autoscaler.execute(
            _decision_record("SCALE_UP", 1, 2, 72.0, dry_run=False, opa_allowed=False, opa_status="OPA_DENY"),
            opa_result=OPAPolicyValidationResult("RegoOPAValidator", True, False, "DENY", "OPA_DENY", "Cooldown active", ["Cooldown active"]),
        )
        self.assertEqual(deny_res.execution_status, "REJECTED_OPA_DENY")
        self.assertEqual(deny_res.standby_pod_status, "STANDBY_BLOCKED")
        self.assertFalse(deny_res.standby_executed)
        self.assertEqual(len(runner.write_calls), 0)

    def test_standby_api_error_handling(self) -> None:
        def error_runner(cmd: list[str] | tuple[str, ...], timeout: float) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(list(cmd), 1, "", "api server unavailable")

        mgr = KubectlStandbyPodManager(StandbyConfig(), runner_fn=error_runner)
        with self.assertRaises(StandbyManagerError):
            mgr.get_standby_status()

    def test_end_to_end_stage4_dry_run_pipeline_on_live_npz(self) -> None:
        cfg = AutoscalerConfig()
        runner = FakeStandbyClusterRunner(primary_replicas=1, standby_replicas=1, standby_ready=True, standby_active=False)
        actuator = KubectlAppsV1Actuator(cfg.kubernetes, runner_fn=runner, sleep_fn=lambda _: None)
        mgr = KubectlStandbyPodManager(cfg.standby, runner_fn=runner, sleep_fn=lambda _: None)
        autoscaler = CustomAutoscaler(cfg, actuator=actuator, standby_manager=mgr, dry_run=True)
        controller = PredictiveAutoscalerController(cfg)
        npz_path = ROOT / "outputs" / "k8s_live_collection" / "workload_primary" / "workload_primary_sequence_L10.npz"

        res = run_stage4_pipeline(
            cfg=cfg,
            npz_path=npz_path,
            controller=controller,
            autoscaler=autoscaler,
            save_outputs=False,
        )
        self.assertTrue(res.dry_run)
        self.assertEqual(res.target_cpu_util_percent, 50.0)
        self.assertEqual(res.opa_policy_status, "OPA_ALLOW")
        self.assertEqual(res.standby_action, "DRY_RUN_STANDBY_HOLD")
        self.assertTrue(res.standby_traffic_isolated)
        self.assertEqual(len(runner.write_calls), 0)


if __name__ == "__main__":
    unittest.main()
