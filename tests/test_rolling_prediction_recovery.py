"""Tests for continuous rolling-window BiLSTM CPU prediction & restart recovery."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
from typing import Any, Callable, Dict, List
import unittest

from fastapi.testclient import TestClient

from src.autoscaler.config import (
    AutoscalerConfig,
    KubernetesConfig,
    OPAConfig,
    PredictorConfig,
    PrometheusConfig,
    ScalingPolicyConfig,
    StandbyConfig,
)
from src.autoscaler_service.k8s_incluster import InClusterK8sClient
from src.autoscaler_service.service import AutoscalerServiceRuntime
from src.prediction_service.app import create_app
from src.prediction_service.service import PredictionServiceRuntime


# Cleanly 900s-aligned base timestamp: 2026-12-16T00:00:00Z approx
T0 = (1_797_379_200 // 900) * 900


def _iso(ts: int) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _build_stream_prom(
    get_active_bins: Callable[[], List[int]],
    *,
    scrapes_per_bin: int = 60,
):
    """Fake Prometheus backend that answers both single-bin and range inventory queries."""

    defaults = {
        "cpu_util_percent": 31.0,
        "mem_util_percent": 27.5,
        "net_in_bps": 44000.0,
        "net_out_bps": 41000.0,
        "disk_read_bytes_per_sec": 290000.0,
        "disk_write_bytes_per_sec": 145000.0,
    }

    def _query(endpoint: str, params: Dict[str, str]) -> Dict[str, Any]:
        q = params.get("query", "")
        if q == "up":
            return {"status": "success", "data": {"resultType": "vector", "result": []}}

        active_bins = sorted(set(get_active_bins()))

        if endpoint == "query_range" and q.startswith("max by"):
            start_ts = int(float(params["start"]))
            end_ts = int(float(params["end"]))
            in_range = [b for b in active_bins if start_ts <= b <= end_ts]
            values = [[b, "1"] for b in in_range]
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
                if eval_ts in active_bins
                else []
            )
            return {"status": "success", "data": {"resultType": "vector", "result": result}}

        feat = q.split("{", 1)[0]
        base_val = defaults.get(feat, 10.0)
        eval_time = int(float(params["time"]))
        if "[15m]" in q:
            target_bins = [eval_time] if eval_time in active_bins else []
        else:
            target_bins = [b for b in active_bins if (eval_time - 10 * 900) < b <= eval_time]

        samples: List[List[Any]] = []
        for b_ts in target_bins:
            offset_idx = (b_ts - T0) // 900
            for s_idx in range(scrapes_per_bin):
                t_sample = b_ts - 900 + 15 + s_idx * 15
                if t_sample > b_ts:
                    t_sample = float(b_ts) - 0.1
                val = base_val + (offset_idx % 20) * 0.4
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


def _make_k8s_client() -> InClusterK8sClient:
    def _http_get(url: str, _headers: Dict[str, str], _timeout: float) -> str:
        if "/deployments/workload-primary" in url:
            return json.dumps({"spec": {"replicas": 1}, "status": {"readyReplicas": 1, "availableReplicas": 1}})
        if "/deployments/standby-workload-primary" in url:
            return json.dumps({"spec": {"replicas": 1}, "status": {"readyReplicas": 1, "availableReplicas": 1}})
        if "/pods?" in url:
            return json.dumps(
                {
                    "items": [
                        {
                            "metadata": {
                                "name": "standby-workload-primary-abc",
                                "labels": {"app": "workload-primary", "standby-state": "inactive"},
                            },
                            "status": {
                                "phase": "Running",
                                "conditions": [{"type": "Ready", "status": "True"}],
                            },
                        }
                    ]
                }
            )
        return json.dumps({"items": []})

    tmp = tempfile.NamedTemporaryFile(delete=False)
    tmp.write(b"fake-token")
    tmp.close()
    return InClusterK8sClient(
        api_base_url="https://kubernetes.default.svc",
        token_path=Path(tmp.name),
        ca_path=Path(tmp.name),
        read_only=True,
        http_get_fn=_http_get,
    )


class TestRollingPredictionAndRecovery(unittest.TestCase):
    def setUp(self) -> None:
        self.pred_cfg = PredictorConfig()
        self.prom_cfg = PrometheusConfig(prometheus_url="http://prometheus.project-system.svc.cluster.local:9090")

    def test_01_initial_startup_recovers_10_persisted_bins_immediately(self) -> None:
        bins = [T0 + k * 900 for k in range(10)]  # Obs 1..10
        now_ts = float(bins[-1] + 25)

        rt = PredictionServiceRuntime(
            self.pred_cfg,
            self.prom_cfg,
            rolling_enabled=False,
            auto_recover_on_startup=True,
            query_fn=_build_stream_prom(lambda: bins),
            time_fn=lambda: now_ts,
        )
        recov = rt.recover_on_startup()
        self.assertEqual(recov["action"], "PREDICTED")
        self.assertFalse(recov["duplicate_skipped"])
        latest = rt.get_latest()
        self.assertTrue(latest["available"])
        self.assertEqual(latest["input_window"]["timestamps"], bins)
        self.assertEqual(latest["target_timestamp"], _iso(bins[-1] + 900))  # Predicts Obs 11

    def test_02_rolling_advancement_when_obs_11_and_12_and_13_arrive(self) -> None:
        # Start with Obs 1..10
        bins = [T0 + k * 900 for k in range(10)]
        clock = {"now": float(bins[-1] + 20)}

        rt = PredictionServiceRuntime(
            self.pred_cfg,
            self.prom_cfg,
            rolling_enabled=False,
            auto_recover_on_startup=True,
            query_fn=_build_stream_prom(lambda: bins),
            time_fn=lambda: clock["now"],
        )
        recov = rt.recover_on_startup()
        self.assertEqual(recov["action"], "PREDICTED")
        self.assertEqual(rt.get_history()["count"], 1)
        w1 = rt.get_latest()["input_window"]["timestamps"]
        self.assertEqual(w1, [T0 + k * 900 for k in range(0, 10)])
        self.assertEqual(rt.get_latest()["target_timestamp"], _iso(T0 + 10 * 900))  # P11

        # Obs 11 completes -> advances [1..10] -> [2..11] and predicts P12
        bins.append(T0 + 10 * 900)
        clock["now"] = float(bins[-1] + 20)
        s11 = rt.step_rolling_once()
        self.assertEqual(s11["action"], "PREDICTED")
        w2 = rt.get_latest()["input_window"]["timestamps"]
        self.assertEqual(w2, [T0 + k * 900 for k in range(1, 11)])
        self.assertEqual(rt.get_latest()["target_timestamp"], _iso(T0 + 11 * 900))  # P12

        # Obs 12 completes -> advances [2..11] -> [3..12] and predicts P13
        bins.append(T0 + 11 * 900)
        clock["now"] = float(bins[-1] + 20)
        s12 = rt.step_rolling_once()
        self.assertEqual(s12["action"], "PREDICTED")
        w3 = rt.get_latest()["input_window"]["timestamps"]
        self.assertEqual(w3, [T0 + k * 900 for k in range(2, 12)])
        self.assertEqual(rt.get_latest()["target_timestamp"], _iso(T0 + 12 * 900))  # P13

        # Obs 13 completes -> advances [3..12] -> [4..13] and predicts P14
        bins.append(T0 + 12 * 900)
        clock["now"] = float(bins[-1] + 20)
        s13 = rt.step_rolling_once()
        self.assertEqual(s13["action"], "PREDICTED")
        w4 = rt.get_latest()["input_window"]["timestamps"]
        self.assertEqual(w4, [T0 + k * 900 for k in range(3, 13)])
        hist = rt.get_history(limit=10)
        self.assertEqual(hist["count"], 4)
        self.assertEqual(hist["history"][0]["target_timestamp"], _iso(T0 + 13 * 900))

    def test_03_service_restart_restores_latest_10_bins_without_150m_wait(self) -> None:
        # Prometheus persists Obs 1..11 across pod restart
        persisted_bins = [T0 + k * 900 for k in range(11)]
        prom_fn = _build_stream_prom(lambda: persisted_bins)
        clock_val = float(persisted_bins[-1] + 30)

        rt1 = PredictionServiceRuntime(
            self.pred_cfg,
            self.prom_cfg,
            rolling_enabled=False,
            query_fn=prom_fn,
            time_fn=lambda: clock_val,
        )
        r1 = rt1.recover_on_startup()
        self.assertEqual(r1["action"], "PREDICTED")
        self.assertEqual(rt1.get_latest()["input_window"]["window_end_iso"], _iso(persisted_bins[-1]))

        # Simulate container restart -> fresh in-memory state, same Prometheus TSDB
        rt2 = PredictionServiceRuntime(
            self.pred_cfg,
            self.prom_cfg,
            rolling_enabled=False,
            query_fn=prom_fn,
            time_fn=lambda: clock_val + 15.0,
        )
        recov2 = rt2.recover_on_startup()
        self.assertEqual(recov2["action"], "PREDICTED")
        self.assertEqual(rt2.get_latest()["input_window"]["timestamps"], persisted_bins[-10:])
        status = rt2.probe_status()
        self.assertEqual(status["readiness_state"], "READY")
        self.assertEqual(status["valid_observations_available"], 10)
        self.assertTrue(status["waiting_for_new_telemetry"])
        self.assertEqual(status["last_successful_prediction_status"], "SUCCEEDED")

    def test_04_minikube_restart_brief_vs_long_gap_persisted_tsdb(self) -> None:
        # Case A: brief Minikube reboot (< 2m) keeps all 10 bins >=50 scrapes intact -> immediate recovery
        intact_bins = [T0 + k * 900 for k in range(10)]
        rt_brief = PredictionServiceRuntime(
            self.pred_cfg,
            self.prom_cfg,
            rolling_enabled=False,
            query_fn=_build_stream_prom(lambda: intact_bins, scrapes_per_bin=52),
            time_fn=lambda: float(intact_bins[-1] + 40),
        )
        res_brief = rt_brief.recover_on_startup()
        self.assertEqual(res_brief["action"], "PREDICTED")

        # Case B: overnight Minikube downtime creates real gap between T0..T9 and T20..T22
        yesterday = [T0 + k * 900 for k in range(10)]
        today = [T0 + k * 900 for k in range(20, 23)]  # 3 bins after gap
        rt_gap = PredictionServiceRuntime(
            self.pred_cfg,
            self.prom_cfg,
            rolling_enabled=False,
            query_fn=_build_stream_prom(lambda: yesterday + today),
            time_fn=lambda: float(today[-1] + 20),
        )
        res_gap = rt_gap.recover_on_startup()
        self.assertEqual(res_gap["action"], "PREDICTED")
        self.assertTrue(res_gap["recovered_from_persisted_tsdb"])
        self.assertEqual(rt_gap.get_latest()["input_window"]["timestamps"], yesterday)
        st = rt_gap.probe_status()
        self.assertEqual(st["readiness_state"], "WAITING_FOR_10_BINS")
        self.assertEqual(st["valid_observations_available"], 3)  # Post-gap live count does NOT bridge gap
        self.assertTrue(st["rolling_scheduler"]["recovered_from_persisted_tsdb"])
        self.assertEqual(st["rolling_scheduler"]["active_rolling_window_count"], 10)
        self.assertIsNotNone(st["persisted_historical_window"])
        self.assertEqual(st["persisted_historical_window"]["window_end_iso"], _iso(yesterday[-1]))

        # Subsequent tick must NOT bridge T9 -> T20..T22 or emit duplicate predictions
        dup_tick = rt_gap.step_rolling_once()
        self.assertEqual(dup_tick["action"], "WAITING_FOR_NEW_BIN")
        self.assertTrue(dup_tick["duplicate_skipped"])
        self.assertEqual(rt_gap.get_history()["count"], 1)

    def test_05_genuine_midstream_gap_rejected_never_interpolated(self) -> None:
        # 4 valid bins, 2 missing bins, 3 recent valid bins -> live tail only 3/10
        gapped_bins = [T0 + k * 900 for k in [0, 1, 2, 3, 6, 7, 8]]
        clock_now = float((T0 + 8 * 900) + 15)
        rt = PredictionServiceRuntime(
            self.pred_cfg,
            self.prom_cfg,
            rolling_enabled=False,
            query_fn=_build_stream_prom(lambda: gapped_bins),
            time_fn=lambda: clock_now,
        )
        st = rt.probe_status()
        self.assertEqual(st["readiness_state"], "WAITING_FOR_10_BINS")
        self.assertEqual(st["valid_observations_available"], 3)
        self.assertTrue(st["gap_detected"])

        step = rt.step_rolling_once()
        self.assertEqual(step["action"], "WAITING_FOR_TELEMETRY")
        self.assertEqual(rt.get_history()["count"], 0)

        client = TestClient(create_app(rt))
        resp = client.post(f"/api/prediction/run?end_ts={T0 + 8 * 900}")
        self.assertEqual(resp.status_code, 422)

    def test_06_no_duplicate_prediction_in_service_and_autoscaler(self) -> None:
        bins = [T0 + k * 900 for k in range(10)]
        clock = {"now": float(bins[-1] + 20)}
        pred_rt = PredictionServiceRuntime(
            self.pred_cfg,
            self.prom_cfg,
            rolling_enabled=False,
            query_fn=_build_stream_prom(lambda: bins),
            time_fn=lambda: clock["now"],
        )
        recov = pred_rt.recover_on_startup()
        self.assertEqual(recov["action"], "PREDICTED")

        # Polling again without new bin skips duplicate window
        s_dup1 = pred_rt.step_rolling_once()
        clock["now"] += 30.0
        s_dup2 = pred_rt.step_rolling_once()
        self.assertEqual(s_dup1["action"], "WAITING_FOR_NEW_BIN")
        self.assertTrue(s_dup1["duplicate_skipped"])
        self.assertEqual(s_dup2["action"], "WAITING_FOR_NEW_BIN")
        self.assertTrue(s_dup2["duplicate_skipped"])
        self.assertEqual(pred_rt.get_history()["count"], 1)
        self.assertEqual(pred_rt.probe_status()["rolling_scheduler"]["duplicate_windows_skipped"], 2)

        # Connect autoscaler consuming pred_rt.get_latest()
        cfg = AutoscalerConfig(
            prometheus=self.prom_cfg,
            predictor=self.pred_cfg,
            policy=ScalingPolicyConfig(dry_run=True),
            opa=OPAConfig(),
            kubernetes=KubernetesConfig(),
            standby=StandbyConfig(),
        )
        auto_rt = AutoscalerServiceRuntime(
            cfg=cfg,
            prediction_service_url="http://bilstm-prediction-service:8004",
            dry_run=True,
            allow_live_mode=False,
            admin_token="tok",
            k8s_client=_make_k8s_client(),
            prediction_fetch_fn=lambda _u, _t: pred_rt.get_latest(),
            http_health_fn=lambda _u, _t: (True, "OK"),
            time_fn=lambda: clock["now"],
        )

        c1 = auto_rt.run_cycle()
        self.assertEqual(c1["cycle_status"], "DRY_RUN_NOOP")
        self.assertFalse(c1.get("already_processed", False))

        # Second cycle against same unchanged prediction must skip duplicate processing
        clock["now"] += 20.0
        c2 = auto_rt.run_cycle()
        self.assertEqual(c2["cycle_status"], "DUPLICATE_PREDICTION_SKIPPED")
        self.assertTrue(c2["already_processed"])
        self.assertTrue(c2["duplicate_prediction_skipped"])
        self.assertEqual(auto_rt.status()["duplicate_predictions_skipped"], 1)

        # Once Obs 11 arrives, prediction advances and autoscaler processes the new prediction once
        bins.append(T0 + 10 * 900)
        clock["now"] = float(bins[-1] + 20)
        s_next = pred_rt.step_rolling_once()
        self.assertEqual(s_next["action"], "PREDICTED")

        c3 = auto_rt.run_cycle()
        self.assertEqual(c3["cycle_status"], "DRY_RUN_NOOP")
        self.assertFalse(c3.get("already_processed", False))
        c4 = auto_rt.run_cycle()
        self.assertEqual(c4["cycle_status"], "DUPLICATE_PREDICTION_SKIPPED")

    def test_07_december_15_recovery_advancement_no_dup_and_autoscaler_staleness(self) -> None:
        # Exact persisted December 15 window: 2026-12-15T12:45:00Z .. 2026-12-15T15:00:00Z
        dec15_end = 1_797_346_800
        dec15_bins = [dec15_end - (9 - k) * 900 for k in range(10)]
        bins = list(dec15_bins)
        # Overnight restart clock: 2026-12-16T03:55:00Z (~13h after Dec 15 window)
        clock = {"now": float(dec15_end + 13 * 3600)}

        rt = PredictionServiceRuntime(
            self.pred_cfg,
            self.prom_cfg,
            rolling_enabled=False,
            persisted_search_hours=72,
            query_fn=_build_stream_prom(lambda: bins),
            time_fn=lambda: clock["now"],
        )

        # 1. Startup restoration of Dec 15 10 observations & immediate BiLSTM prediction
        recov = rt.recover_on_startup()
        self.assertEqual(recov["action"], "PREDICTED")
        self.assertTrue(recov["recovered_from_persisted_tsdb"])
        latest1 = rt.get_latest()
        self.assertEqual(latest1["input_window"]["timestamps"], dec15_bins)
        self.assertEqual(latest1["target_timestamp"], "2026-12-15T15:15:00Z")

        # 2. Stale/historical Dec 15 prediction rejected by autoscaler for live scaling (DRY_RUN)
        cfg = AutoscalerConfig(
            prometheus=self.prom_cfg,
            predictor=self.pred_cfg,
            policy=ScalingPolicyConfig(dry_run=True),
            opa=OPAConfig(),
            kubernetes=KubernetesConfig(),
            standby=StandbyConfig(),
        )
        auto_rt = AutoscalerServiceRuntime(
            cfg=cfg,
            prediction_service_url="http://bilstm-prediction-service:8004",
            dry_run=True,
            allow_live_mode=False,
            admin_token="tok",
            k8s_client=_make_k8s_client(),
            prediction_fetch_fn=lambda _u, _t: rt.get_latest(),
            http_health_fn=lambda _u, _t: (True, "OK"),
            time_fn=lambda: clock["now"],
        )
        cycle_stale = auto_rt.run_cycle()
        self.assertEqual(cycle_stale["cycle_status"], "PREDICTION_UNAVAILABLE")
        self.assertIn("Expired forecast horizon", cycle_stale["reason"])
        self.assertIsNone(cycle_stale["opa_result"])

        # 3. No duplicate prediction when unchanged
        dup = rt.step_rolling_once()
        self.assertEqual(dup["action"], "WAITING_FOR_NEW_BIN")
        self.assertTrue(dup["duplicate_skipped"])
        self.assertEqual(rt.get_history()["count"], 1)

        # 4. Advancement when contiguous observation arrives (15:15:00Z): oldest dropped, newest appended
        bins.append(dec15_end + 900)
        s_adv = rt.step_rolling_once()
        self.assertEqual(s_adv["action"], "PREDICTED")
        latest2 = rt.get_latest()
        self.assertEqual(latest2["input_window"]["timestamps"], dec15_bins[1:] + [dec15_end + 900])
        self.assertEqual(latest2["input_window"]["window_start_iso"], "2026-12-15T13:00:00Z")
        self.assertEqual(latest2["input_window"]["window_end_iso"], "2026-12-15T15:15:00Z")
        self.assertEqual(latest2["target_timestamp"], "2026-12-15T15:30:00Z")
        self.assertEqual(rt.get_history()["count"], 2)


if __name__ == "__main__":
    unittest.main()
