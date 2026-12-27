"""Unit tests for Stage 2 OPA Rego Policy Validator & 50% Target Integration."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.autoscaler.config import AutoscalerConfig, OPAConfig, ScalingPolicyConfig
from src.autoscaler.opa_validator import RegoOPAValidator, build_opa_input_payload
from src.autoscaler.predictor import PredictionResult
from src.autoscaler.scaling_policy import ScalingPolicyEngine, ScalingRecommendation


def _sample_prediction(pred_cpu: float = 32.3517) -> PredictionResult:
    return PredictionResult(
        model_id="bitbrains_unidirectional_lstm",
        predicted_cpu_util_percent=pred_cpu,
        last_observed_cpu_util_percent=28.4673,
        predicted_scaled_value=2.119133,
        horizon_minutes=15,
        window_start_iso="2026-12-10T12:00:00Z",
        window_end_iso="2026-12-10T14:15:00Z",
        target_iso="2026-12-10T14:30:00Z",
        inference_latency_ms=5.0,
        num_parameters=53953,
    )


class TestOPARegoPolicyValidator(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = AutoscalerConfig()
        self.policy_cfg = self.cfg.policy
        self.engine = ScalingPolicyEngine(self.policy_cfg)
        self.validator = RegoOPAValidator(self.cfg.opa, self.policy_cfg)

    def test_allow_hold_and_scale_up_and_scale_down(self) -> None:
        # 1. HOLD around/below 50% at 1 replica
        rec_hold = self.engine.recommend(52.0, current_replicas=1, now_epoch=1796912100.0)
        res_hold = self.validator.validate(
            rec_hold, _sample_prediction(52.0), "lstm-experiments", "workload-primary", 1796912100.0
        )
        self.assertTrue(res_hold.policy_evaluated)
        self.assertTrue(res_hold.allowed)
        self.assertEqual(res_hold.decision, "ALLOW")

        # 2. SCALE_UP at 72% -> ceil(72/50) = 2
        rec_up = self.engine.recommend(72.0, current_replicas=1, now_epoch=1796912100.0)
        res_up = self.validator.validate(
            rec_up, _sample_prediction(72.0), "lstm-experiments", "workload-primary", 1796912100.0
        )
        self.assertTrue(res_up.allowed)
        self.assertEqual(res_up.decision, "ALLOW")

        # 3. SCALE_DOWN at 22% on 2 replicas -> ceil(44/50) = 1
        rec_down = self.engine.recommend(22.0, current_replicas=2, now_epoch=1796912100.0)
        res_down = self.validator.validate(
            rec_down, _sample_prediction(22.0), "lstm-experiments", "workload-primary", 1796912100.0
        )
        self.assertTrue(res_down.allowed)
        self.assertEqual(res_down.decision, "ALLOW")

    def test_boundary_conditions(self) -> None:
        # Below 35%: SCALE_DOWN on 3 replicas (3*16=48% < 50%) -> ALLOW
        rec_down = self.engine.recommend(16.0, current_replicas=3, now_epoch=1796912100.0)
        self.assertEqual(rec_down.decision, "SCALE_DOWN")
        res_down = self.validator.validate(
            rec_down, _sample_prediction(16.0), "lstm-experiments", "workload-primary", 1796912100.0
        )
        self.assertTrue(res_down.allowed)

        # 35% to below 50% (49.9%): HOLD -> ALLOW
        rec_hold = self.engine.recommend(49.9, current_replicas=1, now_epoch=1796912100.0)
        self.assertEqual(rec_hold.decision, "HOLD")
        res_hold = self.validator.validate(
            rec_hold, _sample_prediction(49.9), "lstm-experiments", "workload-primary", 1796912100.0
        )
        self.assertTrue(res_hold.allowed)

        # Exact scale_up_threshold=50.0% -> SCALE_UP to 2 -> ALLOW
        rec_50 = self.engine.recommend(50.0, current_replicas=1, now_epoch=1796912100.0)
        self.assertEqual(rec_50.decision, "SCALE_UP")
        self.assertEqual(rec_50.recommended_replicas, 2)
        res_50 = self.validator.validate(
            rec_50, _sample_prediction(50.0), "lstm-experiments", "workload-primary", 1796912100.0
        )
        self.assertTrue(res_50.allowed)

        # Above 50% (50.1%) -> SCALE_UP to 2 -> ALLOW
        rec_above = self.engine.recommend(50.1, current_replicas=1, now_epoch=1796912100.0)
        self.assertEqual(rec_above.decision, "SCALE_UP")
        self.assertEqual(rec_above.recommended_replicas, 2)
        res_above = self.validator.validate(
            rec_above, _sample_prediction(50.1), "lstm-experiments", "workload-primary", 1796912100.0
        )
        self.assertTrue(res_above.allowed)

        # Exact cooldown boundary: elapsed == 900s -> ALLOW
        rec_cd_ok = self.engine.recommend(72.0, current_replicas=1, now_epoch=2900.0, last_scale_epoch=2000.0)
        res_cd_ok = self.validator.validate(
            rec_cd_ok, _sample_prediction(72.0), "lstm-experiments", "workload-primary", 2900.0, last_scale_epoch=2000.0
        )
        self.assertEqual(rec_cd_ok.decision, "SCALE_UP")
        self.assertTrue(res_cd_ok.allowed)

        # Exact CPU boundary: 100.0% on 1 replica -> 2 replicas
        rec_100 = self.engine.recommend(100.0, current_replicas=1, now_epoch=2900.0)
        res_100 = self.validator.validate(
            rec_100, _sample_prediction(100.0), "lstm-experiments", "workload-primary", 2900.0
        )
        self.assertTrue(res_100.allowed)

    def test_deny_replica_bounds_violations(self) -> None:
        base_rec = ScalingRecommendation("SCALE_UP", 5, 8, 6, 80.0, 50.0, 66.67, [], "tampered max")
        res_max = self.validator.validate(
            base_rec, _sample_prediction(80.0), "lstm-experiments", "workload-primary", 1796912100.0
        )
        self.assertFalse(res_max.allowed)
        self.assertEqual(res_max.decision, "DENY")
        self.assertTrue(any("max_replicas" in v for v in res_max.violations))

        payload_min = build_opa_input_payload(
            ScalingRecommendation("HOLD", 1, 1, 1, 20.0, 50.0, 20.0, [], "min"),
            _sample_prediction(20.0),
            self.policy_cfg,
            "lstm-experiments",
            "workload-primary",
            1796912100.0,
        )
        payload_min["recommendation"]["min_replicas"] = 2
        res_min = self.validator.validate_raw_payload(payload_min)
        self.assertFalse(res_min.allowed)
        self.assertEqual(res_min.decision, "DENY")

    def test_deny_cooldown_violation(self) -> None:
        tampered = ScalingRecommendation("SCALE_UP", 1, 2, 2, 72.0, 50.0, 36.0, [], "bypassed cooldown")
        res = self.validator.validate(
            tampered,
            _sample_prediction(72.0),
            "lstm-experiments",
            "workload-primary",
            now_epoch=2500.0,
            last_scale_epoch=2000.0,
        )
        self.assertFalse(res.allowed)
        self.assertEqual(res.decision, "DENY")
        self.assertTrue(any("Cooldown" in v for v in res.violations))

    def test_deny_resource_limits_cpu_and_memory(self) -> None:
        rec = ScalingRecommendation("SCALE_UP", 2, 4, 4, 95.0, 50.0, 47.5, [], "test resource")
        payload_cpu = build_opa_input_payload(
            rec, _sample_prediction(95.0), self.policy_cfg, "lstm-experiments", "workload-primary", 1796912100.0
        )
        payload_cpu["resources"]["node_allocatable_cpu_cores"] = 2.0  # budget=1.6 < 4*0.8=3.2
        res_cpu = self.validator.validate_raw_payload(payload_cpu)
        self.assertFalse(res_cpu.allowed)
        self.assertTrue(any("CPU resource limit" in v for v in res_cpu.violations))

        payload_mem = build_opa_input_payload(
            rec, _sample_prediction(95.0), self.policy_cfg, "lstm-experiments", "workload-primary", 1796912100.0
        )
        payload_mem["resources"]["node_allocatable_mem_mib"] = 512.0  # budget=409.6 < 4*256=1024
        res_mem = self.validator.validate_raw_payload(payload_mem)
        self.assertFalse(res_mem.allowed)
        self.assertTrue(any("Memory resource limit" in v for v in res_mem.violations))

    def test_deny_premature_scale_up_and_oscillation_scale_down(self) -> None:
        # Premature SCALE_UP at 49.0% (< 50% threshold)
        rec_up_bad = ScalingRecommendation("SCALE_UP", 1, 2, 2, 49.0, 50.0, 24.5, [], "premature")
        res_up_bad = self.validator.validate(
            rec_up_bad, _sample_prediction(49.0), "lstm-experiments", "workload-primary", 1796912100.0
        )
        self.assertFalse(res_up_bad.allowed)
        self.assertEqual(res_up_bad.decision, "DENY")

        # Scale down from 2 -> 1 at 30% projects 60% >= 50% scale_up_threshold
        rec_down_bad = ScalingRecommendation("SCALE_DOWN", 2, 1, 1, 30.0, 50.0, 60.0, [], "oscillation")
        res_down_bad = self.validator.validate(
            rec_down_bad, _sample_prediction(30.0), "lstm-experiments", "workload-primary", 1796912100.0
        )
        self.assertFalse(res_down_bad.allowed)
        self.assertEqual(res_down_bad.decision, "DENY")

    def test_deny_invalid_and_missing_fields(self) -> None:
        res_empty = self.validator.validate_raw_payload({})
        self.assertFalse(res_empty.allowed)
        self.assertEqual(res_empty.decision, "DENY")

        rec_ok = self.engine.recommend(32.3517, 1, 1796912100.0)
        bad_payload = build_opa_input_payload(
            rec_ok, _sample_prediction(32.3517), self.policy_cfg, "lstm-experiments", "workload-primary", 1796912100.0
        )
        bad_payload["recommendation"]["predicted_cpu_util_percent"] = 120.0
        bad_payload["recommendation"]["decision"] = "SCALE_UP"  # inconsistent with replicas 1->1
        res_bad = self.validator.validate_raw_payload(bad_payload)
        self.assertFalse(res_bad.allowed)
        self.assertEqual(res_bad.decision, "DENY")
        self.assertGreaterEqual(len(res_bad.violations), 2)

    def test_fail_closed_when_opa_binary_missing(self) -> None:
        bad_opa_cfg = OPAConfig(opa_bin_path=Path("nonexistent/opa.exe"))
        fail_validator = RegoOPAValidator(bad_opa_cfg, self.policy_cfg)
        rec_ok = self.engine.recommend(32.3517, 1, 1796912100.0)
        res = fail_validator.validate(
            rec_ok, _sample_prediction(32.3517), "lstm-experiments", "workload-primary", 1796912100.0
        )
        self.assertFalse(res.policy_evaluated)
        self.assertFalse(res.allowed)
        self.assertEqual(res.status, "OPA_ERROR")

    def test_stage1_saved_decision_evaluated_through_opa(self) -> None:
        stage1_path = ROOT / "outputs" / "predictive_autoscaling" / "stage1_dry_run_decision.json"
        stage1 = json.loads(stage1_path.read_text(encoding="utf-8"))

        # Stage 1 used target_cpu_util_percent=60.0 -> rejected by Stage 2's 50% OPA policy
        payload_stage1 = {
            "recommendation": {
                "namespace": stage1["namespace"],
                "deployment_name": stage1["deployment_name"],
                "decision": stage1["decision"],
                "current_replicas": stage1["current_replicas"],
                "raw_desired_replicas": stage1["raw_desired_replicas"],
                "recommended_replicas": stage1["recommended_replicas"],
                "predicted_cpu_util_percent": stage1["predicted_cpu_util_percent"],
                "target_cpu_util_percent": 60.0,
                "scale_up_threshold_percent": 65.0,
                "scale_down_threshold_percent": 35.0,
                "min_replicas": 1,
                "max_replicas": 5,
                "cooldown_seconds": 900,
                "now_epoch": 1796912100.0,
                "last_scale_epoch": None,
                "dry_run": stage1["dry_run"],
            },
            "resources": {
                "per_replica_cpu_request_cores": 0.8,
                "per_replica_mem_request_mib": 256.0,
                "node_allocatable_cpu_cores": 12.0,
                "node_allocatable_mem_mib": 6816.76,
                "max_cluster_cpu_utilization_fraction": 0.80,
                "max_cluster_mem_utilization_fraction": 0.80,
            },
        }
        res_60 = self.validator.validate_raw_payload(payload_stage1)
        self.assertFalse(res_60.allowed)
        self.assertEqual(res_60.decision, "DENY")

        # Same telemetry evaluated under 50% target -> ALLOWED
        payload_50 = json.loads(json.dumps(payload_stage1))
        payload_50["recommendation"]["target_cpu_util_percent"] = 50.0
        payload_50["recommendation"]["scale_up_threshold_percent"] = 50.0
        res_50 = self.validator.validate_raw_payload(payload_50)
        self.assertTrue(res_50.allowed)
        self.assertEqual(res_50.decision, "ALLOW")


if __name__ == "__main__":
    unittest.main()
