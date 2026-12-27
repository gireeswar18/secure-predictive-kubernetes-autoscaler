"""Unit and API tests for the Stage 3 Bitbrains BiLSTM Prediction Service."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List
import unittest
import urllib.error

from fastapi.testclient import TestClient
import numpy as np
import torch

from src.autoscaler.config import FEATURES_6, PredictorConfig, PrometheusConfig, ROOT_DIR
from src.autoscaler.prom_aggregation import WindowValidationError
from src.autoscaler.prom_window_fetcher import TelemetryWindow, validate_telemetry_window
from src.prediction_service.app import create_app
from src.prediction_service.service import PredictionServiceRuntime


BASE_END_TS = 1_797_330_000  # Divisible by 900? Let's ensure exact 900-aligned end_ts
ALIGNED_END_TS = (BASE_END_TS // 900) * 900
TEN_TIMESTAMPS = [ALIGNED_END_TS - (9 - k) * 900 for k in range(10)]


def _build_fake_prom_query(
    *,
    complete_bins: int = 10,
    scrapes_per_bin: int = 60,
    missing_feature: str | None = None,
    override_value: Any = None,
    override_bin_idx: int = 9,
    unreachable: bool = False,
):
    """Build deterministic fake Prometheus query_fn respecting raw range-vector contracts."""

    def _query(endpoint: str, params: Dict[str, str]) -> Dict[str, Any]:
        if unreachable:
            raise urllib.error.URLError("Connection refused")

        q = params.get("query", "")
        if q == "up":
            return {"status": "success", "data": {"resultType": "vector", "result": []}}

        active_ts = TEN_TIMESTAMPS[10 - complete_bins :] if complete_bins > 0 else []

        if endpoint == "query_range" and q.startswith("max by"):
            values = [[ts, "1"] for ts in active_ts]
            result = (
                [
                    {
                        "metric": {
                            "namespace": "lstm-experiments",
                            "pod": "workload-primary-0",
                            "container": "workload-engine",
                        },
                        "values": values,
                    }
                ]
                if values
                else []
            )
            return {"status": "success", "data": {"resultType": "matrix", "result": result}}

        if endpoint == "query" and q.startswith("max by"):
            eval_ts = int(float(params["time"]))
            result = (
                [
                    {
                        "metric": {
                            "namespace": "lstm-experiments",
                            "pod": "workload-primary-0",
                            "container": "workload-engine",
                        },
                        "value": [eval_ts, "1"],
                    }
                ]
                if eval_ts in active_ts
                else []
            )
            return {"status": "success", "data": {"resultType": "vector", "result": result}}

        feat = q.split("{", 1)[0]
        if missing_feature and feat == missing_feature:
            return {"status": "success", "data": {"resultType": "matrix", "result": []}}

        defaults = {
            "cpu_util_percent": 32.5,
            "mem_util_percent": 28.0,
            "net_in_bps": 45000.0,
            "net_out_bps": 42000.0,
            "disk_read_bytes_per_sec": 300000.0,
            "disk_write_bytes_per_sec": 150000.0,
        }
        base_val = defaults.get(feat, 10.0)

        samples: List[List[Any]] = []
        # Populate raw 15s samples inside each active bin `(ts - 900, ts]`
        eval_time = int(float(params["time"]))
        target_bins = [ts for ts in active_ts if ts <= eval_time]
        if "[15m]" in q:
            target_bins = [eval_time] if eval_time in active_ts else []

        for b_ts in target_bins:
            bin_idx = TEN_TIMESTAMPS.index(b_ts)
            for s_idx in range(scrapes_per_bin):
                t_sample = b_ts - 900 + 15 + s_idx * 15
                if t_sample > b_ts:
                    t_sample = float(b_ts) - 0.1
                val: Any = base_val + bin_idx * 0.5
                if override_value is not None and feat == "cpu_util_percent" and bin_idx == override_bin_idx:
                    val = override_value
                samples.append([float(t_sample), str(val)])

        return {
            "status": "success",
            "data": {
                "resultType": "matrix",
                "result": (
                    [
                        {
                            "metric": {
                                "__name__": feat,
                                "namespace": "lstm-experiments",
                                "pod": "workload-primary-0",
                                "container": "workload-engine",
                                "instance": "10.244.0.10:9100",
                            },
                            "values": samples,
                        }
                    ]
                    if samples
                    else []
                ),
            },
        }

    return _query


class TestBitbrainsPredictionService(unittest.TestCase):
    def setUp(self) -> None:
        self.pred_cfg = PredictorConfig(model_dir=ROOT_DIR / "outputs" / "bitbrains_bilstm")
        self.prom_cfg = PrometheusConfig(prometheus_url="http://mock-prom:9090")

    def test_01_checkpoint_scalers_and_hashes_loaded(self) -> None:
        rt = PredictionServiceRuntime(
            self.pred_cfg,
            self.prom_cfg,
            query_fn=_build_fake_prom_query(complete_bins=10),
            time_fn=lambda: float(ALIGNED_END_TS + 10),
        )
        self.assertTrue(rt.model_loaded)
        self.assertEqual(rt.model_tag, "bitbrains_bilstm")
        self.assertEqual(rt.predictor.num_parameters, 140609)
        self.assertEqual(set(rt.artifact_hashes.keys()), {"config.json", "model_checkpoint.pt", "scaler_x.joblib", "scaler_y.joblib"})
        client = TestClient(create_app(rt))
        h = client.get("/healthz")
        self.assertEqual(h.status_code, 200)
        self.assertTrue(h.json()["model_loaded"])

    def test_02_broken_model_dir_reports_model_load_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_cfg = PredictorConfig(model_dir=Path(tmp))
            rt = PredictionServiceRuntime(
                bad_cfg,
                self.prom_cfg,
                query_fn=_build_fake_prom_query(complete_bins=10),
                time_fn=lambda: float(ALIGNED_END_TS + 10),
            )
            self.assertFalse(rt.model_loaded)
            client = TestClient(create_app(rt))
            self.assertEqual(client.get("/healthz").status_code, 503)
            st = client.get("/api/prediction/status")
            self.assertEqual(st.status_code, 200)
            self.assertEqual(st.json()["readiness_state"], "MODEL_LOAD_ERROR")
            self.assertEqual(client.post("/api/prediction/run").status_code, 503)

    def test_03_feature_order_and_input_shape_enforced(self) -> None:
        X = np.ones((1, 10, 6), dtype=np.float32) * 10.0
        ts = np.asarray(TEN_TIMESTAMPS, dtype=np.int64)
        with self.assertRaises(WindowValidationError):
            validate_telemetry_window(X, ts, tuple(reversed(FEATURES_6)))
        with self.assertRaises(WindowValidationError):
            validate_telemetry_window(np.ones((1, 9, 6), dtype=np.float32), ts[:9], FEATURES_6)
        with self.assertRaises(WindowValidationError):
            validate_telemetry_window(np.ones((1, 10, 5), dtype=np.float32), ts, FEATURES_6)

    def test_04_scaling_inverse_scaling_and_successful_run(self) -> None:
        rt = PredictionServiceRuntime(
            self.pred_cfg,
            self.prom_cfg,
            query_fn=_build_fake_prom_query(complete_bins=10),
            time_fn=lambda: float(ALIGNED_END_TS + 10),
        )
        client = TestClient(create_app(rt))

        # Before running, latest returns unavailable without fake forecast
        pre_latest = client.get("/api/prediction/latest").json()
        self.assertFalse(pre_latest["available"])
        self.assertIsNone(pre_latest["prediction"])
        self.assertEqual(client.get("/api/prediction/history").json()["count"], 0)

        st = client.get("/api/prediction/status").json()
        self.assertEqual(st["readiness_state"], "READY")
        self.assertEqual(st["complete_bins_available"], 10)
        self.assertEqual(st["features"], list(FEATURES_6))

        resp = client.post(f"/api/prediction/run?end_ts={ALIGNED_END_TS}")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["model_tag"], "bitbrains_bilstm")
        self.assertEqual(body["horizon_minutes"], 15)
        self.assertEqual(body["input_window"]["shape"], [1, 10, 6])

        # Verify exact manual StandardScaler + BiLSTM + inverse_transform parity
        X = np.asarray(body["input_window"]["values"], dtype=np.float32).reshape(1, 10, 6)
        X_scaled = rt.predictor.scaler_x.transform(X.reshape(-1, 6)).reshape(1, 10, 6).astype(np.float32)
        with torch.no_grad():
            y_scaled = rt.predictor.model(torch.from_numpy(X_scaled)).cpu().numpy().reshape(-1, 1)
        expected_cpu = round(float(rt.predictor.scaler_y.inverse_transform(y_scaled).ravel()[0]), 4)
        self.assertAlmostEqual(body["predicted_cpu_util_percent"], expected_cpu, places=4)

        latest = client.get("/api/prediction/latest").json()
        self.assertTrue(latest["available"])
        self.assertAlmostEqual(latest["predicted_cpu_util_percent"], expected_cpu, places=4)
        self.assertEqual(client.get("/api/prediction/history").json()["count"], 1)

    def test_05_fewer_than_10_bins_rejected_without_fake_history(self) -> None:
        rt = PredictionServiceRuntime(
            self.pred_cfg,
            self.prom_cfg,
            query_fn=_build_fake_prom_query(complete_bins=6),
            time_fn=lambda: float(ALIGNED_END_TS + 10),
        )
        client = TestClient(create_app(rt))
        st = client.get("/api/prediction/status").json()
        self.assertEqual(st["readiness_state"], "WAITING_FOR_10_BINS")
        self.assertEqual(st["complete_bins_available"], 6)

        run_resp = client.post(f"/api/prediction/run?end_ts={ALIGNED_END_TS}")
        self.assertEqual(run_resp.status_code, 422)
        self.assertEqual(run_resp.json()["detail"]["status"], "WAITING_FOR_10_BINS")
        self.assertEqual(client.get("/api/prediction/history").json()["count"], 0)
        self.assertFalse(client.get("/api/prediction/latest").json()["available"])

    def test_06_missing_feature_rejected(self) -> None:
        rt = PredictionServiceRuntime(
            self.pred_cfg,
            self.prom_cfg,
            query_fn=_build_fake_prom_query(complete_bins=10, missing_feature="disk_write_bytes_per_sec"),
            time_fn=lambda: float(ALIGNED_END_TS + 10),
        )
        client = TestClient(create_app(rt))
        self.assertEqual(client.get("/api/prediction/status").json()["readiness_state"], "TELEMETRY_INCOMPLETE")
        self.assertEqual(client.post(f"/api/prediction/run?end_ts={ALIGNED_END_TS}").status_code, 422)

    def test_07_incomplete_bin_scrapes_rejected(self) -> None:
        rt = PredictionServiceRuntime(
            self.pred_cfg,
            self.prom_cfg,
            query_fn=_build_fake_prom_query(complete_bins=10, scrapes_per_bin=30),
            time_fn=lambda: float(ALIGNED_END_TS + 10),
        )
        client = TestClient(create_app(rt))
        self.assertEqual(client.get("/api/prediction/status").json()["complete_bins_available"], 0)
        self.assertEqual(client.post(f"/api/prediction/run?end_ts={ALIGNED_END_TS}").status_code, 422)

    def test_08_nan_inf_negative_values_rejected(self) -> None:
        for bad_val in ("NaN", "Inf", "-5.0", "125.0"):
            with self.subTest(bad_val=bad_val):
                rt = PredictionServiceRuntime(
                    self.pred_cfg,
                    self.prom_cfg,
                    query_fn=_build_fake_prom_query(complete_bins=10, override_value=bad_val),
                    time_fn=lambda: float(ALIGNED_END_TS + 10),
                )
                client = TestClient(create_app(rt))
                resp = client.post(f"/api/prediction/run?end_ts={ALIGNED_END_TS}")
                self.assertEqual(resp.status_code, 422)
                self.assertEqual(resp.json()["detail"]["status"], "TELEMETRY_INCOMPLETE")

    def test_09_prometheus_unavailable_fails_closed(self) -> None:
        rt = PredictionServiceRuntime(
            self.pred_cfg,
            self.prom_cfg,
            query_fn=_build_fake_prom_query(unreachable=True),
            time_fn=lambda: float(ALIGNED_END_TS + 10),
        )
        client = TestClient(create_app(rt))
        st = client.get("/api/prediction/status").json()
        self.assertFalse(st["prometheus_available"])
        self.assertEqual(st["readiness_state"], "PROMETHEUS_UNAVAILABLE")

        run_resp = client.post(f"/api/prediction/run?end_ts={ALIGNED_END_TS}")
        self.assertEqual(run_resp.status_code, 503)
        self.assertEqual(run_resp.json()["detail"]["status"], "PROMETHEUS_UNAVAILABLE")

    def test_10_history_records_only_actual_successes(self) -> None:
        fail_flag = {"fail": True}
        ok_q = _build_fake_prom_query(complete_bins=10)
        bad_q = _build_fake_prom_query(complete_bins=4)

        def _toggle(ep: str, params: Dict[str, str]) -> Dict[str, Any]:
            return bad_q(ep, params) if fail_flag["fail"] else ok_q(ep, params)

        rt = PredictionServiceRuntime(
            self.pred_cfg,
            self.prom_cfg,
            query_fn=_toggle,
            time_fn=lambda: float(ALIGNED_END_TS + 10),
        )
        client = TestClient(create_app(rt))
        self.assertEqual(client.post(f"/api/prediction/run?end_ts={ALIGNED_END_TS}").status_code, 422)
        self.assertEqual(client.get("/api/prediction/history").json()["count"], 0)

        fail_flag["fail"] = False
        r1 = client.post(f"/api/prediction/run?end_ts={ALIGNED_END_TS}")
        self.assertEqual(r1.status_code, 200)
        self.assertFalse(r1.json()["duplicate_skipped"])

        # Repeat identical window without force -> deduplicated, history stays 1
        r_dup = client.post(f"/api/prediction/run?end_ts={ALIGNED_END_TS}")
        self.assertEqual(r_dup.status_code, 200)
        self.assertTrue(r_dup.json()["duplicate_skipped"])
        self.assertEqual(client.get("/api/prediction/history?limit=10").json()["count"], 1)

        # Explicit force=true re-runs and records a second entry
        r2 = client.post(f"/api/prediction/run?end_ts={ALIGNED_END_TS}&force=true")
        self.assertEqual(r2.status_code, 200)
        self.assertFalse(r2.json()["duplicate_skipped"])
        hist = client.get("/api/prediction/history?limit=10").json()
        self.assertEqual(hist["count"], 2)
        self.assertEqual(hist["history"][0]["model_tag"], "bitbrains_bilstm")

        status = client.get(f"/api/prediction/status?end_ts={ALIGNED_END_TS}").json()
        self.assertEqual(status["valid_observations_available"], 10)
        self.assertEqual(status["required_observations"], 10)
        self.assertIn("latest_observation_timestamp", status)
        self.assertIn("waiting_for_new_telemetry", status)
        self.assertEqual(status["last_successful_prediction_status"], "SUCCEEDED")


if __name__ == "__main__":
    unittest.main()
