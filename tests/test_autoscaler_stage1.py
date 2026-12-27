"""Unit tests for Stage 1 Predictive Autoscaling (updated for 50% CPU target & Stage 2 OPA seam)."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.autoscaler.config import (
    AutoscalerConfig,
    FEATURES_6,
    PredictorConfig,
    PrometheusConfig,
    ScalingPolicyConfig,
)
from src.autoscaler.controller import PredictiveAutoscalerController
from src.autoscaler.predictor import CPUPredictor
from src.autoscaler.prom_window_fetcher import (
    PromWindowFetcher,
    TelemetryWindow,
    WindowValidationError,
    validate_telemetry_window,
)
from src.autoscaler.scaling_policy import ScalingPolicyEngine


def _make_valid_window(cpu_val: float = 30.0) -> TelemetryWindow:
    ts = np.array([1796904000 + i * 900 for i in range(10)], dtype=np.int64)
    X = np.zeros((1, 10, 6), dtype=np.float32)
    X[0, :, 0] = cpu_val
    X[0, :, 1] = 25.0
    X[0, :, 2] = 200_000.0
    X[0, :, 3] = 195_000.0
    X[0, :, 4] = 1_500_000.0
    X[0, :, 5] = 800_000.0
    counts = [{f: 60 for f in FEATURES_6} for _ in range(10)]
    return TelemetryWindow(
        X=X,
        timestamps=ts,
        features=FEATURES_6,
        namespace="lstm-experiments",
        deployment_name="workload-primary",
        container="workload-engine",
        scrape_counts_per_step=counts,
        source="unit_test",
    )


class TestInputValidation(unittest.TestCase):
    def test_valid_window_passes(self) -> None:
        w = _make_valid_window()
        validate_telemetry_window(
            w.X,
            w.timestamps,
            w.features,
            scrape_counts_per_step=w.scrape_counts_per_step,
            min_scrapes_per_bin=50,
        )

    def test_rejects_wrong_shape(self) -> None:
        w = _make_valid_window()
        with self.assertRaises(WindowValidationError):
            validate_telemetry_window(w.X[:, :9, :], w.timestamps[:9], w.features)

    def test_rejects_nan_and_inf(self) -> None:
        w = _make_valid_window()
        bad_nan = w.X.copy()
        bad_nan[0, 3, 2] = np.nan
        with self.assertRaises(WindowValidationError):
            validate_telemetry_window(bad_nan, w.timestamps, w.features)

        bad_inf = w.X.copy()
        bad_inf[0, 0, 0] = np.inf
        with self.assertRaises(WindowValidationError):
            validate_telemetry_window(bad_inf, w.timestamps, w.features)

    def test_rejects_feature_order_mismatch(self) -> None:
        w = _make_valid_window()
        swapped = (FEATURES_6[1], FEATURES_6[0], *FEATURES_6[2:])
        with self.assertRaises(WindowValidationError):
            validate_telemetry_window(w.X, w.timestamps, swapped)

    def test_rejects_non_contiguous_timestamps(self) -> None:
        w = _make_valid_window()
        bad_ts = w.timestamps.copy()
        bad_ts[5:] += 900
        with self.assertRaises(WindowValidationError):
            validate_telemetry_window(w.X, bad_ts, w.features)

    def test_rejects_incomplete_scrapes(self) -> None:
        w = _make_valid_window()
        w.scrape_counts_per_step[6]["cpu_util_percent"] = 38
        with self.assertRaises(WindowValidationError):
            validate_telemetry_window(
                w.X,
                w.timestamps,
                w.features,
                scrape_counts_per_step=w.scrape_counts_per_step,
                min_scrapes_per_bin=50,
            )

    def test_prom_fetcher_success_and_missing_bin_rejection(self) -> None:
        end_ts = 1796912100
        ts_list = [end_ts - (9 - k) * 900 for k in range(10)]
        metric_labels = {
            "namespace": "lstm-experiments",
            "pod": "workload-primary-59dff7c796-77xcq",
            "container": "workload-engine",
        }
        raw_labels = {**metric_labels, "instance": "10.244.0.5:9100"}

        def _samples_for(bins: list[int]) -> list[list]:
            out = []
            for b_end in bins:
                for k in range(60):
                    out.append([b_end - 885 + k * 15, "25.0"])
            return out

        def mock_query_ok(endpoint: str, params: dict) -> dict:
            q = params["query"]
            if "workload_pod_active" in q:
                return {
                    "status": "success",
                    "data": {"result": [{"metric": metric_labels, "values": [[t, "1"] for t in ts_list]}]},
                }
            return {
                "status": "success",
                "data": {"result": [{"metric": raw_labels, "values": _samples_for(ts_list)}]},
            }

        fetcher_ok = PromWindowFetcher(PrometheusConfig(), query_fn=mock_query_ok)
        w = fetcher_ok.fetch_latest_window(end_ts=end_ts)
        self.assertEqual(w.X.shape, (1, 10, 6))
        self.assertEqual(len(w.scrape_counts_per_step), 10)
        self.assertAlmostEqual(float(w.X[0, 0, 0]), 25.0, places=4)

        gapped_bins = [t for i, t in enumerate(ts_list) if i != 4]

        def mock_query_gap(endpoint: str, params: dict) -> dict:
            q = params["query"]
            if "workload_pod_active" in q:
                return {
                    "status": "success",
                    "data": {"result": [{"metric": metric_labels, "values": [[t, "1"] for t in gapped_bins]}]},
                }
            return {
                "status": "success",
                "data": {"result": [{"metric": raw_labels, "values": _samples_for(gapped_bins)}]},
            }

        fetcher_gap = PromWindowFetcher(PrometheusConfig(), query_fn=mock_query_gap)
        with self.assertRaises(WindowValidationError):
            fetcher_gap.fetch_latest_window(end_ts=end_ts)


class TestPredictorAndScalingPolicy(unittest.TestCase):
    def test_bitbrains_lstm_loads_and_predicts(self) -> None:
        predictor = CPUPredictor(PredictorConfig())
        w = _make_valid_window(cpu_val=30.0)
        res = predictor.predict(w)
        self.assertEqual(res.horizon_minutes, 15)
        self.assertTrue(np.isfinite(res.predicted_cpu_util_percent))
        self.assertGreaterEqual(res.inference_latency_ms, 0.0)

    def test_scaling_up_proportional_50pct_and_max_cap(self) -> None:
        engine = ScalingPolicyEngine(
            ScalingPolicyConfig(
                target_cpu_util_percent=50.0,
                min_replicas=1,
                max_replicas=4,
                scale_up_threshold_percent=50.0,
                scale_down_threshold_percent=35.0,
            )
        )
        # ceil(1 * 72 / 50) = 2
        rec = engine.recommend(predicted_cpu_util_percent=72.0, current_replicas=1, now_epoch=2000.0)
        self.assertEqual(rec.decision, "SCALE_UP")
        self.assertEqual(rec.raw_desired_replicas, 2)
        self.assertEqual(rec.recommended_replicas, 2)

        # ceil(4 * 95 / 50) = 8 -> capped at max_replicas=4
        rec_capped = engine.recommend(predicted_cpu_util_percent=95.0, current_replicas=4, now_epoch=2000.0)
        self.assertEqual(rec_capped.raw_desired_replicas, 8)
        self.assertEqual(rec_capped.recommended_replicas, 4)
        self.assertIn("max_replicas_cap", rec_capped.guardrails_triggered)

    def test_deadband_holds_between_35_and_below_50(self) -> None:
        engine = ScalingPolicyEngine(ScalingPolicyConfig())
        for cpu in (35.1, 45.0, 49.99):
            rec = engine.recommend(predicted_cpu_util_percent=cpu, current_replicas=1, now_epoch=2000.0)
            self.assertEqual(rec.decision, "HOLD", f"Expected HOLD at {cpu}%")
            self.assertEqual(rec.recommended_replicas, 1)

    def test_scale_up_at_exact_50_and_above_50(self) -> None:
        engine = ScalingPolicyEngine(ScalingPolicyConfig())
        for cpu in (50.0, 50.1, 54.57):
            rec = engine.recommend(predicted_cpu_util_percent=cpu, current_replicas=1, now_epoch=2000.0)
            self.assertEqual(rec.decision, "SCALE_UP", f"Expected SCALE_UP at {cpu}%")
            self.assertEqual(rec.recommended_replicas, 2)

    def test_scale_down_and_oscillation_guard(self) -> None:
        engine = ScalingPolicyEngine(ScalingPolicyConfig())
        # 3 * 16 / 50 = 0.96 -> ceil = 1, projected 48% < 55% -> SCALE_DOWN to 1
        rec_down = engine.recommend(predicted_cpu_util_percent=16.0, current_replicas=3, now_epoch=2000.0)
        self.assertEqual(rec_down.decision, "SCALE_DOWN")
        self.assertEqual(rec_down.recommended_replicas, 1)

        # Oscillation guard when scaling down would push per-replica load >= scale_up_threshold
        osc_engine = ScalingPolicyEngine(
            ScalingPolicyConfig(
                target_cpu_util_percent=70.0,
                scale_up_threshold_percent=65.0,
                scale_down_threshold_percent=35.0,
            )
        )
        rec_hold = osc_engine.recommend(predicted_cpu_util_percent=34.0, current_replicas=2, now_epoch=2000.0)
        self.assertEqual(rec_hold.decision, "HOLD")
        self.assertEqual(rec_hold.recommended_replicas, 2)
        self.assertIn("scale_down_oscillation_guard", rec_hold.guardrails_triggered)

    def test_cooldown_and_resource_guardrail(self) -> None:
        engine = ScalingPolicyEngine(
            ScalingPolicyConfig(
                cooldown_seconds=900,
                node_allocatable_cpu_cores=2.0,
                per_replica_cpu_request_cores=0.8,
                max_cluster_cpu_utilization_fraction=0.80,
                max_replicas=5,
            )
        )
        rec_res = engine.recommend(predicted_cpu_util_percent=95.0, current_replicas=2, now_epoch=5000.0)
        self.assertEqual(rec_res.recommended_replicas, 2)
        self.assertTrue(any(g.startswith("cluster_resource_cap") for g in rec_res.guardrails_triggered))

        rec_cd = engine.recommend(
            predicted_cpu_util_percent=72.0,
            current_replicas=1,
            now_epoch=2500.0,
            last_scale_epoch=2000.0,
        )
        self.assertEqual(rec_cd.decision, "HOLD_COOLDOWN")
        self.assertEqual(rec_cd.recommended_replicas, 1)

    def test_controller_dry_run_executes_opa_and_preserves_standby_seam(self) -> None:
        cfg = AutoscalerConfig()
        controller = PredictiveAutoscalerController(cfg)
        w = _make_valid_window(cpu_val=30.0)
        record = controller.evaluate_window(w, current_replicas=1, now_epoch=1796912100.0)
        self.assertTrue(record.dry_run)
        self.assertFalse(record.actuation_executed)
        self.assertTrue(record.opa_policy_evaluated)
        self.assertTrue(record.opa_allowed)
        self.assertEqual(record.opa_policy_status, "OPA_ALLOW")
        self.assertEqual(record.standby_pod_status, "PENDING_STANDBY_STAGE")


if __name__ == "__main__":
    unittest.main()
