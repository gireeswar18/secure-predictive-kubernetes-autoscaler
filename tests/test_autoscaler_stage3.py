"""Unit tests for Stage 3 Custom Autoscaler & Kubernetes AppsV1 Actuator."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.autoscaler.autoscaler import CustomAutoscaler, DRY_RUN, run_stage3_pipeline
from src.autoscaler.config import AutoscalerConfig, FEATURES_6, KubernetesConfig, ScalingPolicyConfig
from src.autoscaler.controller import ControllerDecisionRecord, PredictiveAutoscalerController
from src.autoscaler.k8s_actuator import KubectlAppsV1Actuator, KubernetesAPIError
from src.autoscaler.opa_validator import OPAPolicyValidationResult
from src.autoscaler.prom_window_fetcher import TelemetryWindow
from src.autoscaler.standby_manager import StandbyPoolStatus, StandbyTransitionResult


class _OfflineStandbyStub:
    """Minimal standby hook stub so Stage 3 actuator tests remain hermetic offline."""

    def get_standby_status(self) -> StandbyPoolStatus:
        return StandbyPoolStatus(
            namespace="lstm-experiments",
            standby_deployment="workload-primary-standby",
            deployment_deployed=False,
            spec_replicas=0,
            ready_replicas=0,
            available_replicas=0,
            active_traffic_pods=(),
            inactive_warm_pods=(),
            pods=(),
            lifecycle_state="NOT_DEPLOYED",
        )

    def activate(self, desired_active_pods: int, opa_allowed: bool | None, opa_policy_status: str, dry_run: bool = True) -> StandbyTransitionResult:
        raise AssertionError("Not used directly in Stage 3 unit tests")

    def deactivate(self, opa_allowed: bool | None, opa_policy_status: str, dry_run: bool = True, scale_to_warm: bool = False) -> StandbyTransitionResult:
        raise AssertionError("Not used directly in Stage 3 unit tests")

    def coordinate(
        self,
        decision: str,
        current_replicas: int,
        recommended_replicas: int,
        opa_allowed: bool | None,
        opa_policy_status: str,
        dry_run: bool = True,
    ) -> StandbyTransitionResult:
        return StandbyTransitionResult(
            executed=False,
            dry_run=dry_run,
            action="STANDBY_STUB",
            status="STANDBY_STUB",
            previous_state="NOT_DEPLOYED",
            new_state="NOT_DEPLOYED",
            namespace="lstm-experiments",
            standby_deployment="workload-primary-standby",
            opa_allowed=opa_allowed,
            spec_replicas=0,
            ready_replicas=0,
            active_traffic_pods=0,
            verified_ready=False,
            traffic_isolated=True,
            command_preview="stub",
            reason="Stage 3 offline standby stub",
            timestamp_iso="2026-12-11T12:30:00Z",
        )


def _k8s_deployment_json(replicas: int, ready: int, available: int) -> str:
    return json.dumps(
        {
            "apiVersion": "apps/v1",
            "kind": "Deployment",
            "metadata": {"name": "workload-primary", "namespace": "lstm-experiments", "generation": 3},
            "spec": {"replicas": replicas},
            "status": {
                "replicas": ready,
                "readyReplicas": ready,
                "availableReplicas": available,
                "updatedReplicas": ready,
                "observedGeneration": 3,
            },
        }
    )


def _make_controller_record(
    decision: str = "SCALE_UP",
    current_replicas: int = 1,
    raw_desired_replicas: int = 2,
    recommended_replicas: int = 2,
    predicted_cpu: float = 72.0,
    dry_run: bool = True,
    opa_policy_evaluated: bool = True,
    opa_allowed: bool | None = True,
    opa_policy_status: str = "OPA_ALLOW",
    opa_reason: str = "All OPA autoscaling policy checks passed.",
) -> ControllerDecisionRecord:
    return ControllerDecisionRecord(
        evaluated_at_iso="2026-12-11T12:30:00Z",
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
        inference_latency_ms=4.5,
        current_replicas=current_replicas,
        raw_desired_replicas=raw_desired_replicas,
        recommended_replicas=recommended_replicas,
        decision=decision,
        reason="unit test recommendation",
        guardrails_triggered="none",
        opa_policy_evaluated=opa_policy_evaluated,
        opa_allowed=opa_allowed,
        opa_policy_status=opa_policy_status,
        opa_reason=opa_reason,
        standby_pod_status="PENDING_STANDBY_STAGE",
        actuation_executed=False,
    )


class FakeKubectlRunner:
    """In-memory mock for kubectl get / patch Deployment responses."""

    def __init__(self, initial_replicas: int = 1, ready_delay_reads: int = 0) -> None:
        self.spec_replicas = initial_replicas
        self.ready_replicas = initial_replicas
        self.available_replicas = initial_replicas
        self.ready_delay_reads = ready_delay_reads
        self.calls: list[list[str]] = []
        self.patch_calls: list[list[str]] = []
        self._reads_since_patch = 0

    def __call__(self, cmd: list[str] | tuple[str, ...], timeout_sec: float) -> subprocess.CompletedProcess[str]:
        args = list(cmd)
        self.calls.append(args)
        if len(args) >= 3 and args[1] == "get" and args[2] == "deployment":
            if self._reads_since_patch > 0 and self.ready_replicas != self.spec_replicas:
                if self._reads_since_patch >= self.ready_delay_reads:
                    self.ready_replicas = self.spec_replicas
                    self.available_replicas = self.spec_replicas
            self._reads_since_patch += 1
            return subprocess.CompletedProcess(
                args=args,
                returncode=0,
                stdout=_k8s_deployment_json(self.spec_replicas, self.ready_replicas, self.available_replicas),
                stderr="",
            )
        if len(args) >= 3 and args[1] == "patch" and args[2] == "deployment":
            self.patch_calls.append(args)
            patch_idx = args.index("-p") + 1
            patch_obj = json.loads(args[patch_idx])
            self.spec_replicas = int(patch_obj["spec"]["replicas"])
            self._reads_since_patch = 1
            if self.ready_delay_reads == 0:
                self.ready_replicas = self.spec_replicas
                self.available_replicas = self.spec_replicas
            return subprocess.CompletedProcess(args=args, returncode=0, stdout="deployment.apps/workload-primary patched", stderr="")
        return subprocess.CompletedProcess(args=args, returncode=1, stdout="", stderr="Unsupported mock command")


class TestCustomAutoscalerStage3(unittest.TestCase):
    def test_default_safety_constants_preserved(self) -> None:
        self.assertTrue(DRY_RUN)
        cfg = AutoscalerConfig()
        self.assertTrue(cfg.policy.dry_run)
        self.assertEqual(cfg.policy.target_cpu_util_percent, 50.0)
        self.assertEqual(cfg.policy.scale_up_threshold_percent, 50.0)
        self.assertEqual(cfg.policy.scale_down_threshold_percent, 35.0)
        self.assertEqual(cfg.policy.cooldown_seconds, 900)

    def test_dry_run_mode_permits_plan_without_modifying_replicas(self) -> None:
        runner = FakeKubectlRunner(initial_replicas=1)
        actuator = KubectlAppsV1Actuator(KubernetesConfig(), runner_fn=runner, sleep_fn=lambda _: None)
        autoscaler = CustomAutoscaler(
            AutoscalerConfig(),
            actuator=actuator,
            standby_manager=_OfflineStandbyStub(),
            dry_run=True,
        )

        rec = _make_controller_record(decision="SCALE_UP", current_replicas=1, raw_desired_replicas=2, recommended_replicas=2)
        res = autoscaler.execute(rec)

        self.assertTrue(res.dry_run)
        self.assertFalse(res.actuation_executed)
        self.assertEqual(res.execution_action, "DRY_RUN_SCALE_UP")
        self.assertEqual(res.execution_status, "DRY_RUN_PLANNED")
        self.assertEqual(res.k8s_previous_replicas, 1)
        self.assertEqual(res.requested_replicas, 2)
        self.assertEqual(res.k8s_resulting_replicas, 1)
        self.assertEqual(len(runner.patch_calls), 0)
        self.assertEqual(runner.spec_replicas, 1)

    def test_opa_deny_and_errors_fail_closed_with_zero_k8s_calls(self) -> None:
        runner = FakeKubectlRunner(initial_replicas=1)
        actuator = KubectlAppsV1Actuator(KubernetesConfig(), runner_fn=runner)
        autoscaler = CustomAutoscaler(AutoscalerConfig(), actuator=actuator, dry_run=False)

        # 1. OPA DENY blocks actuation
        rec_deny = _make_controller_record(
            decision="SCALE_UP",
            current_replicas=1,
            recommended_replicas=2,
            dry_run=False,
            opa_policy_evaluated=True,
            opa_allowed=False,
            opa_policy_status="OPA_DENY",
            opa_reason="Cooldown restriction violated.",
        )
        res_deny = autoscaler.execute(rec_deny)
        self.assertEqual(res_deny.execution_status, "REJECTED_OPA_DENY")
        self.assertFalse(res_deny.actuation_executed)
        self.assertEqual(len(runner.calls), 0)

        # 2. OPA ERROR fails closed
        rec_err = _make_controller_record(
            decision="SCALE_UP",
            current_replicas=1,
            recommended_replicas=2,
            dry_run=False,
            opa_policy_evaluated=False,
            opa_allowed=False,
            opa_policy_status="OPA_ERROR",
            opa_reason="OPA binary timeout",
        )
        res_err = autoscaler.execute(rec_err)
        self.assertEqual(res_err.execution_status, "REJECTED_OPA_ERROR")
        self.assertFalse(res_err.actuation_executed)
        self.assertEqual(len(runner.calls), 0)

        # 3. Missing policy status (e.g., PENDING_OPA_STAGE_2 or None allowed) fails closed
        rec_missing = _make_controller_record(
            decision="HOLD",
            current_replicas=1,
            raw_desired_replicas=1,
            recommended_replicas=1,
            dry_run=False,
            opa_policy_evaluated=False,
            opa_allowed=None,
            opa_policy_status="PENDING_OPA_STAGE_2",
            opa_reason="missing",
        )
        res_missing = autoscaler.execute(rec_missing)
        self.assertEqual(res_missing.execution_status, "REJECTED_MISSING_POLICY")
        self.assertFalse(res_missing.actuation_executed)
        self.assertEqual(len(runner.calls), 0)

        # 4. Explicit conflicting OPAPolicyValidationResult rejected
        rec_allow_fake = _make_controller_record(dry_run=False)
        opa_deny_obj = OPAPolicyValidationResult(
            validator_name="RegoOPAValidator",
            policy_evaluated=True,
            allowed=False,
            decision="DENY",
            status="OPA_DENY",
            reason="Explicit external OPA DENY",
            violations=["Explicit external OPA DENY"],
        )
        res_explicit_deny = autoscaler.execute(rec_allow_fake, opa_result=opa_deny_obj)
        self.assertEqual(res_explicit_deny.execution_status, "REJECTED_OPA_DENY")
        self.assertFalse(res_explicit_deny.actuation_executed)
        self.assertEqual(len(runner.calls), 0)

    def test_invalid_recommendation_and_replica_boundaries(self) -> None:
        runner = FakeKubectlRunner(initial_replicas=1)
        actuator = KubectlAppsV1Actuator(KubernetesConfig(), runner_fn=runner)
        cfg = replace(
            AutoscalerConfig(),
            policy=ScalingPolicyConfig(min_replicas=2, max_replicas=4, dry_run=False),
        )
        autoscaler = CustomAutoscaler(cfg, actuator=actuator, dry_run=False)

        # Inconsistent recommendation (SCALE_UP with recommended <= current)
        bad_dir = _make_controller_record(decision="SCALE_UP", current_replicas=2, raw_desired_replicas=2, recommended_replicas=2, dry_run=False)
        res_bad = autoscaler.execute(bad_dir)
        self.assertEqual(res_bad.execution_status, "REJECTED_INVALID_RECOMMENDATION")
        self.assertEqual(len(runner.calls), 0)

        # Below min_replicas (min=2, requested=1)
        below_min = _make_controller_record(decision="HOLD", current_replicas=1, raw_desired_replicas=1, recommended_replicas=1, dry_run=False)
        res_min = autoscaler.execute(below_min)
        self.assertEqual(res_min.execution_status, "REJECTED_REPLICA_BOUNDS")
        self.assertEqual(len(runner.calls), 0)

        # Above max_replicas (max=4, requested=5)
        above_max = _make_controller_record(decision="SCALE_UP", current_replicas=4, raw_desired_replicas=5, recommended_replicas=5, dry_run=False)
        res_max = autoscaler.execute(above_max)
        self.assertEqual(res_max.execution_status, "REJECTED_REPLICA_BOUNDS")
        self.assertEqual(len(runner.calls), 0)

    def test_mocked_live_scale_up_scale_down_noop_and_readiness_verification(self) -> None:
        cfg = replace(
            AutoscalerConfig(),
            policy=ScalingPolicyConfig(min_replicas=1, max_replicas=5, dry_run=False),
            kubernetes=KubernetesConfig(verify_attempts=3, verify_poll_interval_sec=0.0),
        )

        # 1. Scale-up (1 -> 3) with readiness delay of 1 poll cycle
        runner_up = FakeKubectlRunner(initial_replicas=1, ready_delay_reads=2)
        act_up = KubectlAppsV1Actuator(cfg.kubernetes, runner_fn=runner_up, sleep_fn=lambda _: None)
        ascaler_up = CustomAutoscaler(
            cfg,
            actuator=act_up,
            standby_manager=_OfflineStandbyStub(),
            dry_run=False,
        )

        opa_allow = OPAPolicyValidationResult(
            validator_name="RegoOPAValidator",
            policy_evaluated=True,
            allowed=True,
            decision="ALLOW",
            status="OPA_ALLOW",
            reason="All OPA autoscaling policy checks passed.",
            violations=[],
        )
        res_up = ascaler_up.execute(
            _make_controller_record(decision="SCALE_UP", current_replicas=1, raw_desired_replicas=3, recommended_replicas=3, dry_run=False),
            opa_result=opa_allow,
        )
        self.assertTrue(res_up.actuation_executed)
        self.assertFalse(res_up.dry_run)
        self.assertEqual(res_up.execution_action, "SCALE_UP")
        self.assertEqual(res_up.execution_status, "APPLIED")
        self.assertEqual(res_up.k8s_previous_replicas, 1)
        self.assertEqual(res_up.k8s_resulting_replicas, 3)
        self.assertEqual(res_up.k8s_ready_replicas, 3)
        self.assertTrue(res_up.k8s_verified)
        self.assertEqual(len(runner_up.patch_calls), 1)
        self.assertEqual(runner_up.spec_replicas, 3)

        # 2. Scale-down (3 -> 1)
        res_down = ascaler_up.execute(
            _make_controller_record(decision="SCALE_DOWN", current_replicas=3, raw_desired_replicas=1, recommended_replicas=1, predicted_cpu=15.0, dry_run=False),
            opa_result=opa_allow,
        )
        self.assertTrue(res_down.actuation_executed)
        self.assertEqual(res_down.execution_action, "SCALE_DOWN")
        self.assertEqual(res_down.execution_status, "APPLIED")
        self.assertEqual(res_down.k8s_previous_replicas, 3)
        self.assertEqual(res_down.k8s_resulting_replicas, 1)
        self.assertTrue(res_down.k8s_verified)
        self.assertEqual(len(runner_up.patch_calls), 2)

        # 3. No-op when replicas already match (HOLD 1 -> 1)
        res_noop = ascaler_up.execute(
            _make_controller_record(decision="HOLD", current_replicas=1, raw_desired_replicas=1, recommended_replicas=1, predicted_cpu=32.0, dry_run=False),
            opa_result=opa_allow,
        )
        self.assertFalse(res_noop.actuation_executed)
        self.assertEqual(res_noop.execution_action, "NOOP")
        self.assertEqual(res_noop.execution_status, "NOOP")
        self.assertTrue(res_noop.k8s_verified)
        self.assertEqual(len(runner_up.patch_calls), 2)  # unchanged

    def test_kubernetes_api_errors_handled_safely(self) -> None:
        cfg = replace(AutoscalerConfig(), policy=ScalingPolicyConfig(dry_run=False))

        # 1. kubectl non-zero exit during Deployment read
        def failing_runner(cmd: list[str] | tuple[str, ...], timeout: float) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(args=list(cmd), returncode=1, stdout="", stderr="connection refused")

        act_fail = KubectlAppsV1Actuator(cfg.kubernetes, runner_fn=failing_runner)
        ascaler_fail = CustomAutoscaler(
            cfg, actuator=act_fail, standby_manager=_OfflineStandbyStub(), dry_run=False
        )
        res_fail = ascaler_fail.execute(_make_controller_record(dry_run=False))
        self.assertEqual(res_fail.execution_status, "K8S_API_ERROR")
        self.assertFalse(res_fail.actuation_executed)
        self.assertIn("connection refused", res_fail.reason)

        # 2. Timeout during kubectl patch
        def timeout_patch_runner(cmd: list[str] | tuple[str, ...], timeout: float) -> subprocess.CompletedProcess[str]:
            if "patch" in cmd:
                raise subprocess.TimeoutExpired(cmd=list(cmd), timeout=timeout)
            return subprocess.CompletedProcess(args=list(cmd), returncode=0, stdout=_k8s_deployment_json(1, 1, 1), stderr="")

        act_timeout = KubectlAppsV1Actuator(cfg.kubernetes, runner_fn=timeout_patch_runner)
        ascaler_timeout = CustomAutoscaler(
            cfg, actuator=act_timeout, standby_manager=_OfflineStandbyStub(), dry_run=False
        )
        res_timeout = ascaler_timeout.execute(_make_controller_record(dry_run=False))
        self.assertEqual(res_timeout.execution_status, "K8S_API_ERROR")
        self.assertFalse(res_timeout.actuation_executed)
        self.assertEqual(res_timeout.k8s_previous_replicas, 1)

        # 3. Malformed Deployment JSON raises KubernetesAPIError cleanly
        def bad_json_runner(cmd: list[str] | tuple[str, ...], timeout: float) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(args=list(cmd), returncode=0, stdout="{not-json", stderr="")

        act_bad = KubectlAppsV1Actuator(cfg.kubernetes, runner_fn=bad_json_runner)
        with self.assertRaises(KubernetesAPIError):
            act_bad.get_deployment_status("lstm-experiments", "workload-primary")

    def test_end_to_end_controller_opa_autoscaler_dry_run_on_live_npz(self) -> None:
        cfg = AutoscalerConfig()
        runner = FakeKubectlRunner(initial_replicas=1)
        actuator = KubectlAppsV1Actuator(cfg.kubernetes, runner_fn=runner, sleep_fn=lambda _: None)
        autoscaler = CustomAutoscaler(
            cfg,
            actuator=actuator,
            standby_manager=_OfflineStandbyStub(),
            dry_run=True,
        )
        controller = PredictiveAutoscalerController(cfg)
        npz_path = ROOT / "outputs" / "k8s_live_collection" / "workload_primary" / "workload_primary_sequence_L10.npz"

        exec_res = run_stage3_pipeline(
            cfg=cfg,
            npz_path=npz_path,
            controller=controller,
            autoscaler=autoscaler,
            save_outputs=False,
        )
        self.assertTrue(exec_res.dry_run)
        self.assertFalse(exec_res.actuation_executed)
        self.assertTrue(exec_res.opa_policy_evaluated)
        self.assertTrue(exec_res.opa_allowed)
        self.assertEqual(exec_res.opa_policy_status, "OPA_ALLOW")
        self.assertEqual(exec_res.controller_decision, "HOLD")
        self.assertEqual(exec_res.k8s_previous_replicas, 1)
        self.assertEqual(exec_res.requested_replicas, 1)
        self.assertEqual(exec_res.execution_action, "DRY_RUN_NOOP")
        self.assertEqual(len(runner.patch_calls), 0)


if __name__ == "__main__":
    unittest.main()
