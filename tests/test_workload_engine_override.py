"""Comprehensive Stage 6 Phase 3 unit tests for coordinated CPU override controller."""

from __future__ import annotations

import argparse
import hashlib
from http.server import ThreadingHTTPServer
import json
import math
from pathlib import Path
import random
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request

from src.workload_engine import workload_engine
from src.workload_engine.override_controller import (
    CgroupCpuStat,
    CoordinatedCpuWorker,
    CpuControlArbiter,
    CpuOverrideController,
    OverrideAlreadyActiveError,
    OverrideConfig,
    OverrideRequest,
    authorize_override_request,
    read_cgroup_cpu_stat,
    run_coordinated_worker,
    start_coordinated_http_server,
    validate_override_payload,
)


BASELINE_PATH = Path(__file__).resolve().parents[1] / "src" / "workload_engine" / "workload_engine.py"
EXPECTED_BASELINE_SHA256 = "70d0f1c4268e129d583906eda75a6ac1bf6ab7a9698895e8b6d914b8716053d0"
TEST_TOKEN = "unit-test-operator-secret-token-1234567890"


class FakeClock:
    """Deterministic monotonic + wall clock for fast closed-loop controller tests."""

    def __init__(self, start_mono: float = 100.0, start_wall: float = 1_797_487_200.0) -> None:
        self._mono = start_mono
        self._wall = start_wall

    def mono(self) -> float:
        return self._mono

    def wall(self) -> float:
        return self._wall

    def advance(self, dt: float) -> None:
        self._mono += dt
        self._wall += dt


def _run_simulated_session(
    *,
    scenario_fn,
    req: OverrideRequest | None = None,
    cfg: OverrideConfig | None = None,
    ticks: int = 80,
    dt: float = 0.25,
    scheduled_initial: float = 0.42,
    phase_sequence=None,
) -> dict:
    """Run real `CpuOverrideController._execute_session` against deterministic fake cgroup plant."""
    clock = FakeClock()
    cfg = cfg or OverrideConfig(poll_interval_sec=dt)
    req = req or OverrideRequest(
        target_cores=0.76,
        duration_sec=1080.0,
        soft_backoff_cores=0.81,
        emergency_cores=0.85,
        reason="sim_test",
    )

    stop_ev = threading.Event()
    worker = CoordinatedCpuWorker(stop_ev)
    arbiter = CpuControlArbiter(worker, cfg=cfg)
    arbiter.apply_scheduled_target(scheduled_initial, phase_name="medium_cpu")

    status = workload_engine.StatusState("primary")
    with status.lock:
        status.phase = "medium_cpu"

    state = {
        "usage_usec": 1_000_000,
        "nr_throttled": 0,
        "throttled_usec": 0,
        "tick": 0,
        "history": [],
        "duty_trace": [],
    }

    container_quota_cores = 1.0

    def stat_reader() -> CgroupCpuStat | None:
        k = state["tick"]
        sample = scenario_fn(k, worker._target_cores)
        if sample is None:
            return None
        raw_demand, d_thr = sample
        # Enforce physical 1-core cgroup quota (`cpu.max = 100000 100000`) & CFS stalls when demand > 1.0
        obs_cores = min(container_quota_cores, max(0.0, float(raw_demand)))
        if raw_demand > container_quota_cores and d_thr == 0:
            d_thr = max(1, int(math.ceil((raw_demand - container_quota_cores) * 10.0)))
        if k > 0:
            state["usage_usec"] += int(round(obs_cores * dt * 1_000_000.0))
            state["nr_throttled"] += d_thr
            if d_thr > 0:
                state["throttled_usec"] += 15_000 * d_thr
            state["history"].append((k, obs_cores, worker._target_cores, d_thr))
        return CgroupCpuStat(
            usage_usec=state["usage_usec"],
            nr_throttled=state["nr_throttled"],
            throttled_usec=state["throttled_usec"],
        )

    ctrl = CpuOverrideController(
        arbiter=arbiter,
        stop_event=stop_ev,
        status_state=status,
        cfg=cfg,
        stat_reader=stat_reader,
        mono_fn=clock.mono,
        wall_fn=clock.wall,
    )

    def fake_wait(delay_sec: float) -> bool:
        if state["tick"] >= ticks:
            ctrl._session_cancel.set()
            ctrl._last_termination_reason = "sim_complete"
            return True
        clock.advance(delay_sec)
        state["tick"] += 1
        if phase_sequence and state["tick"] in phase_sequence:
            with status.lock:
                status.phase = phase_sequence[state["tick"]]
        state["duty_trace"].append(worker._target_cores)
        return False

    ctrl._wait_step = fake_wait  # type: ignore[method-assign]
    ctrl.start_override(req)
    ctrl._execute_session()
    return {
        "ctrl": ctrl,
        "arbiter": arbiter,
        "worker": worker,
        "snap": ctrl.snapshot(),
        "history": state["history"],
        "duty_trace": state["duty_trace"],
    }


class TestBaselineIntegrity(unittest.TestCase):
    def test_baseline_file_untouched_sha256(self) -> None:
        raw = BASELINE_PATH.read_bytes()
        self.assertEqual(len(raw.splitlines()), 631)
        self.assertEqual(hashlib.sha256(raw).hexdigest(), EXPECTED_BASELINE_SHA256)


class TestCpuWorkerAndArbiter(unittest.TestCase):
    def test_cpu_worker_thread_time_and_fast_preemption(self) -> None:
        stop_ev = threading.Event()
        worker = CoordinatedCpuWorker(stop_ev, frame_sec=0.02, slice_sec=0.005)
        self.assertIsInstance(worker, workload_engine.CpuWorker)
        worker.start()
        try:
            worker.set_target_cores(0.76)
            time.sleep(0.28)
            tel_active = worker.get_cpu_telemetry()
            self.assertEqual(tel_active.requested_duty, 0.76)
            self.assertGreater(tel_active.cumulative_thread_cpu_ns, 0)
            self.assertGreater(tel_active.actual_worker_cores, 0.05)
            # Single-thread CPU rate is physically bounded by <= 1.0 core (never >1.0 burst)
            self.assertLessEqual(tel_active.actual_worker_cores, 1.0)

            # Drop to zero and verify prompt preemption & idle rate decay
            t0 = time.monotonic()
            worker.set_target_cores(0.0)
            time.sleep(0.06)
            tel_mid = worker.get_cpu_telemetry()
            cpu_after_stop = tel_mid.cumulative_thread_cpu_ns
            time.sleep(0.28)
            tel_idle = worker.get_cpu_telemetry()
            self.assertEqual(tel_idle.requested_duty, 0.0)
            self.assertEqual(tel_idle.cumulative_thread_cpu_ns, cpu_after_stop)
            self.assertLess(tel_idle.actual_worker_cores, tel_active.actual_worker_cores)
            self.assertLess(tel_idle.actual_worker_cores, 0.25)
            self.assertLess(time.monotonic() - t0, 0.50)
        finally:
            stop_ev.set()
            worker.join(timeout=1.5)
        self.assertFalse(worker.is_alive())

    def test_arbiter_exclusive_ownership_and_direct_write_rejection(self) -> None:
        stop_ev = threading.Event()
        worker = CoordinatedCpuWorker(stop_ev)
        arbiter = CpuControlArbiter(worker)

        # Direct call bypassing arbiter must fail once bound
        with self.assertRaises(PermissionError):
            worker.set_target_cores(0.5)
        with self.assertRaises(PermissionError):
            worker.set_frame_sec(0.01)

        self.assertEqual(arbiter.current_owner(), "SCHEDULE")
        self.assertTrue(arbiter.apply_scheduled_target(0.42, "medium_cpu"))
        self.assertFalse(arbiter.apply_override_target(0.60))

        self.assertTrue(arbiter.acquire_override())
        self.assertEqual(arbiter.current_owner(), "OVERRIDE")
        # Baseline starts at 0.0 on acquire, overriding scheduled 0.42
        self.assertEqual(worker.get_cpu_telemetry().requested_duty, 0.0)
        self.assertEqual(worker.frame_sec, OverrideConfig().override_frame_sec)

        # Schedule ticks cannot clobber worker while OVERRIDE owns it
        self.assertFalse(arbiter.apply_scheduled_target(0.78, "high_cpu"))
        self.assertTrue(arbiter.apply_override_target(0.66))
        self.assertEqual(worker.get_cpu_telemetry().requested_duty, 0.66)

        restored = arbiter.release_to_schedule(restore_scheduled=True)
        self.assertEqual(restored, 0.78)
        self.assertEqual(arbiter.current_owner(), "SCHEDULE")
        self.assertEqual(worker.frame_sec, OverrideConfig().normal_frame_sec)
        self.assertEqual(worker.get_cpu_telemetry().requested_duty, 0.78)
        self.assertGreaterEqual(arbiter.stats()["rejected_writes"], 2)


class TestClosedLoopControlAndSafety(unittest.TestCase):
    def test_pi_initialization_baseline_and_convergence_bg_0_10(self) -> None:
        # Scenario: steady 0.10-core background CPU; scheduled target was high (0.78)
        res = _run_simulated_session(
            scenario_fn=lambda k, u: (0.10 + u, 0),
            scheduled_initial=0.78,
            ticks=80,
        )
        snap = res["snap"]
        # First sample (baseline) runs at 0.0 -> 0.10c; first ramped duty starts conservative (<=0.20)
        self.assertEqual(snap["baseline_cores"], 0.1)
        self.assertLessEqual(res["duty_trace"][1], 0.20)
        # Never initialized at scheduled 0.78
        self.assertNotAlmostEqual(res["duty_trace"][1], 0.78, places=2)

        tail_obs = [row[1] for row in res["history"][-20:]]
        settled_mean = sum(tail_obs) / len(tail_obs)
        self.assertAlmostEqual(settled_mean, 0.76, delta=0.015)
        self.assertLess(snap["max_observed_cores"], 0.81)
        self.assertEqual(snap["emergency_hits"], 0)

    def test_background_sudden_increase_plus_0_20_terminates_on_severe_spike(self) -> None:
        # Sudden +0.20 step (0.10 -> 0.30) pushes 0.76c operating point to ~0.9535c (>=0.90c)
        # Safety audit requirement: severe spike must terminate TERMINATED_EMERGENCY, never report OK.
        res = _run_simulated_session(
            scenario_fn=lambda k, u: ((0.10 if k < 40 else 0.30) + u, 0),
            phase_sequence={40: "network_intensive"},
            ticks=90,
        )
        snap = res["snap"]
        self.assertFalse(snap["active"])
        self.assertEqual(snap["safety_status"], "TERMINATED_EMERGENCY")
        self.assertEqual(snap["last_termination_reason"], "emergency_severe_spike_breached")
        self.assertEqual(snap["emergency_hits"], 1)
        self.assertGreaterEqual(snap["max_observed_cores"], 0.90)
        self.assertLessEqual(snap["max_observed_cores"], 1.0)
        self.assertEqual(snap["arbiter_owner"], "SCHEDULE")
        self.assertEqual(res["worker"].get_cpu_telemetry().requested_duty, 0.42)

    def test_moderate_step_plus_0_11_single_0_85_hit_recovers_with_non_ok_status(self) -> None:
        # +0.11 step (0.10 -> 0.21) triggers a single [0.85, 0.90) emergency hit (~0.87c),
        # immediately zeroes worker, stabilizes at 0.76c, and preserves non-OK recovery audit status.
        res = _run_simulated_session(
            scenario_fn=lambda k, u: ((0.10 if k < 40 else 0.21) + u, 0),
            ticks=90,
        )
        snap = res["snap"]
        self.assertEqual(snap["emergency_hits"], 1)
        self.assertEqual(snap["safety_status"], "RECOVERED_AFTER_EMERGENCY")
        tail_obs = [row[1] for row in res["history"][-20:]]
        self.assertAlmostEqual(sum(tail_obs) / len(tail_obs), 0.76, delta=0.02)
        self.assertEqual(snap["arbiter_owner"], "SCHEDULE")

    def test_worker_execution_lower_than_requested_duty(self) -> None:
        # Worker delivers 80% of requested duty; hard_worker_cap=0.80 stays strictly < 0.81/0.85.
        res = _run_simulated_session(
            scenario_fn=lambda k, u: (0.10 + 0.80 * u, 0),
            ticks=90,
        )
        cfg = OverrideConfig()
        self.assertLess(cfg.hard_worker_cap, cfg.default_soft_backoff_cores)
        self.assertLess(cfg.hard_worker_cap, cfg.default_emergency_cores)
        self.assertLessEqual(max(res["duty_trace"]), cfg.hard_worker_cap)
        tail_obs = [row[1] for row in res["history"][-20:]]
        self.assertAlmostEqual(sum(tail_obs) / len(tail_obs), 0.74, delta=0.02)
        self.assertEqual(res["snap"]["emergency_hits"], 0)

    def test_random_cpu_measurement_noise_stability(self) -> None:
        rng = random.Random(12345)
        noises = [rng.uniform(-0.025, 0.025) for _ in range(100)]
        res = _run_simulated_session(
            scenario_fn=lambda k, u: (max(0.0, 0.10 + u + noises[k % len(noises)]), 0),
            ticks=80,
        )
        tail_obs = [row[1] for row in res["history"][-25:]]
        self.assertAlmostEqual(sum(tail_obs) / len(tail_obs), 0.76, delta=0.02)
        self.assertEqual(res["snap"]["emergency_hits"], 0)
        self.assertLess(res["snap"]["max_observed_cores"], 0.81)

    def test_soft_backoff_and_anti_windup_0_81_to_0_85(self) -> None:
        # Step background so plant enters soft backoff [0.81, 0.85) cleanly
        res = _run_simulated_session(
            scenario_fn=lambda k, u: ((0.10 if k < 40 else 0.18) + u, 0),
            ticks=80,
        )
        snap = res["snap"]
        self.assertGreaterEqual(snap["soft_backoff_hits"], 1)
        self.assertEqual(snap["emergency_hits"], 0)
        tail_obs = [row[1] for row in res["history"][-20:]]
        self.assertAlmostEqual(sum(tail_obs) / len(tail_obs), 0.76, delta=0.02)

    def test_emergency_threshold_termination_and_schedule_restoration(self) -> None:
        # Persistent 0.86c background respects 1-core quota (clamped <= 1.0, never 1.4997!)
        res = _run_simulated_session(
            scenario_fn=lambda k, u: ((0.10 if k < 30 else 0.86) + u, 0),
            scheduled_initial=0.42,
            ticks=80,
        )
        snap = res["snap"]
        self.assertFalse(snap["active"])
        self.assertEqual(snap["safety_status"], "TERMINATED_EMERGENCY")
        self.assertLessEqual(snap["max_observed_cores"], 1.0)
        # Ownership returned safely and scheduled CPU restored to 0.42
        self.assertEqual(snap["arbiter_owner"], "SCHEDULE")
        self.assertEqual(res["worker"].get_cpu_telemetry().requested_duty, 0.42)
        self.assertEqual(res["worker"].frame_sec, 0.05)

    def test_consecutive_and_windowed_0_85_to_0_89_emergency_breaches(self) -> None:
        # Test 2 consecutive hits strictly inside [0.85, 0.90) -> emergency_threshold_breached
        res_consec = _run_simulated_session(
            scenario_fn=lambda k, u: (0.10 + u if k < 30 else (0.87 if k in (30, 31) else 0.10 + u), 0),
            scheduled_initial=0.42,
            ticks=60,
        )
        self.assertEqual(res_consec["snap"]["safety_status"], "TERMINATED_EMERGENCY")
        self.assertEqual(res_consec["snap"]["last_termination_reason"], "emergency_threshold_breached")
        self.assertEqual(res_consec["snap"]["emergency_hits"], 2)

        # Test 3 spaced spikes inside [0.85, 0.90) within 60s window -> emergency_threshold_breached
        res_win = _run_simulated_session(
            scenario_fn=lambda k, u: (0.87 if k in (25, 45, 65) else 0.10 + u, 0),
            ticks=80,
        )
        self.assertEqual(res_win["snap"]["safety_status"], "TERMINATED_EMERGENCY")
        self.assertEqual(res_win["snap"]["last_termination_reason"], "emergency_threshold_breached")
        self.assertEqual(res_win["snap"]["emergency_hits"], 3)

    def test_no_double_counting_between_worker_and_background(self) -> None:
        # Verify telemetry separates actual worker CPU from total without double-counting
        res = _run_simulated_session(
            scenario_fn=lambda k, u: (min(1.0, 0.12 + u), 0),
            ticks=60,
        )
        snap = res["snap"]
        self.assertLessEqual(snap["max_observed_cores"], 1.0)
        self.assertLessEqual(snap["estimated_background_cores"], snap["ema_cgroup_cores"] + 1e-6)
        self.assertLessEqual(snap["actual_worker_cores"], 1.0)

    def test_repeated_cfs_throttling_backoff_and_failsafe(self) -> None:
        res = _run_simulated_session(
            scenario_fn=lambda k, u: (0.10 + u, 0 if k < 25 else 2),
            ticks=60,
        )
        snap = res["snap"]
        self.assertEqual(snap["safety_status"], "TERMINATED_THROTTLING")
        self.assertEqual(snap["last_termination_reason"], "excessive_cfs_throttling")
        self.assertGreaterEqual(snap["throttle_events"], 8)
        self.assertEqual(snap["arbiter_owner"], "SCHEDULE")
        self.assertEqual(res["worker"].get_cpu_telemetry().requested_duty, 0.42)

    def test_invalid_or_missing_cgroup_telemetry_failsafe(self) -> None:
        res = _run_simulated_session(
            scenario_fn=lambda k, u: (0.10 + u, 0) if k < 20 else None,
            scheduled_initial=0.33,
            ticks=60,
        )
        snap = res["snap"]
        self.assertEqual(snap["safety_status"], "TERMINATED_INVALID_TELEMETRY")
        self.assertEqual(snap["last_termination_reason"], "invalid_cgroup_telemetry")
        self.assertEqual(snap["arbiter_owner"], "SCHEDULE")
        self.assertEqual(res["worker"].get_cpu_telemetry().requested_duty, 0.33)

        # Also check real file parser error cases
        self.assertIsNone(read_cgroup_cpu_stat("/nonexistent/cpu.stat"))
        with tempfile.NamedTemporaryFile("w", delete=False, encoding="utf-8") as tf:
            tf.write("usage_usec 123456\nnr_throttled 3\nthrottled_usec 900\n")
            p = tf.name
        try:
            parsed = read_cgroup_cpu_stat(p)
            self.assertEqual(parsed, CgroupCpuStat(usage_usec=123456, nr_throttled=3, throttled_usec=900))
        finally:
            Path(p).unlink(missing_ok=True)

    def test_automatic_expiry_terminates_cleanly(self) -> None:
        req = OverrideRequest(
            target_cores=0.76,
            duration_sec=30.0,
            soft_backoff_cores=0.81,
            emergency_cores=0.85,
        )
        res = _run_simulated_session(
            scenario_fn=lambda k, u: (0.10 + u, 0),
            req=req,
            scheduled_initial=0.25,
            ticks=200,  # 50s simulated > 30s TTL
        )
        snap = res["snap"]
        self.assertEqual(snap["last_termination_reason"], "expired")
        self.assertFalse(snap["active"])
        self.assertEqual(res["worker"].get_cpu_telemetry().requested_duty, 0.25)


class TestOverrideApiSecurityAndNormalSchedule(unittest.TestCase):
    def _http(
        self,
        url: str,
        *,
        method: str = "GET",
        body: dict | None = None,
        headers: dict | None = None,
    ) -> tuple[int, dict]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req_headers = dict(headers or {})
        if data is not None:
            req_headers.setdefault("Content-Type", "application/json")
        req = urllib.request.Request(url, data=data, method=method, headers=req_headers)
        try:
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                raw = resp.read().decode("utf-8")
                return resp.status, json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as err:
            try:
                raw = err.read().decode("utf-8")
                return err.code, json.loads(raw) if raw.strip() else {}
            finally:
                err.close()

    def test_api_authentication_forwarding_and_validation(self) -> None:
        # Unit-level origin & forwarding checks
        ok, code, _ = authorize_override_request("10.244.0.4", {"Authorization": f"Bearer {TEST_TOKEN}"}, expected_token=TEST_TOKEN)
        self.assertFalse(ok)
        self.assertEqual(code, 403)

        ok, code, _ = authorize_override_request(
            "127.0.0.1",
            {"Authorization": f"Bearer {TEST_TOKEN}", "X-Forwarded-For": "127.0.0.1"},
            expected_token=TEST_TOKEN,
        )
        self.assertFalse(ok)
        self.assertEqual(code, 403)

        ok, code, _ = authorize_override_request("127.0.0.1", {"Authorization": f"Bearer {TEST_TOKEN}"}, expected_token="")
        self.assertFalse(ok)
        self.assertEqual(code, 503)

        # Schema validation checks
        cfg = OverrideConfig()
        with self.assertRaises(ValueError):
            validate_override_payload({"target_cores": 0.90, "duration_sec": 60}, cfg)
        with self.assertRaises(ValueError):
            validate_override_payload({"target_cores": 0.76, "duration_sec": 2101}, cfg)
        with self.assertRaises(ValueError):
            validate_override_payload({"target_cores": 0.76, "duration_sec": 10}, cfg)
        with self.assertRaises(ValueError):
            validate_override_payload({"target_cores": float("nan"), "duration_sec": 120}, cfg)

        # Live local HTTP server (worker mode) + mocked stat_reader
        stop_ev = threading.Event()
        worker = CoordinatedCpuWorker(stop_ev)
        arbiter = CpuControlArbiter(worker, cfg=OverrideConfig(poll_interval_sec=0.05, min_dt_sec=0.01))
        arbiter.apply_scheduled_target(0.18, "low_cpu")
        status = workload_engine.StatusState("primary")
        usec = [1_000_000]

        def fast_stat() -> CgroupCpuStat:
            usec[0] += int(0.15 * 0.05 * 1_000_000)
            return CgroupCpuStat(usage_usec=usec[0])

        ctrl = CpuOverrideController(
            arbiter=arbiter,
            stop_event=stop_ev,
            status_state=status,
            cfg=OverrideConfig(poll_interval_sec=0.05, min_dt_sec=0.01),
            stat_reader=fast_stat,
        )
        worker.start()
        ctrl.start()
        srv = start_coordinated_http_server(
            0,
            status=status,
            override_ctrl=ctrl,
            token_provider=lambda: TEST_TOKEN,
        )
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        try:
            code, _ = self._http(f"{base}/override/cpu", method="POST", body={"target_cores": 0.76, "duration_sec": 60})
            self.assertEqual(code, 401)

            code, body = self._http(
                f"{base}/override/cpu",
                method="POST",
                body={"target_cores": 0.76, "duration_sec": 60},
                headers={"Authorization": f"Bearer {TEST_TOKEN}", "Forwarded": "for=127.0.0.1"},
            )
            self.assertEqual(code, 403)
            self.assertNotIn(TEST_TOKEN, json.dumps(body))

            code, body = self._http(
                f"{base}/override/cpu",
                method="POST",
                body={"target_cores": 0.76, "duration_sec": 60},
                headers={"Authorization": f"Bearer {TEST_TOKEN}"},
            )
            self.assertEqual(code, 200)
            self.assertTrue(body["accepted"])

            # Duplicate active override rejected
            code, _ = self._http(
                f"{base}/override/cpu",
                method="POST",
                body={"target_cores": 0.76, "duration_sec": 60},
                headers={"Authorization": f"Bearer {TEST_TOKEN}"},
            )
            self.assertEqual(code, 409)

            code, st_body = self._http(f"{base}/status")
            self.assertEqual(code, 200)
            self.assertTrue(st_body["override"]["active"])
            self.assertNotIn(TEST_TOKEN, json.dumps(st_body))

            code, stop_body = self._http(
                f"{base}/override/cpu/stop",
                method="POST",
                body={},
                headers={"Authorization": f"Bearer {TEST_TOKEN}"},
            )
            self.assertEqual(code, 200)
            self.assertTrue(stop_body["was_active"])
            self.assertEqual(arbiter.current_owner(), "SCHEDULE")
            self.assertEqual(worker.get_cpu_telemetry().requested_duty, 0.18)
        finally:
            stop_ev.set()
            ctrl.shutdown()
            srv.shutdown()
            srv.server_close()
            ctrl.join(timeout=1.5)
            worker.join(timeout=1.5)

    def test_peer_mode_never_exposes_override_endpoints(self) -> None:
        srv: ThreadingHTTPServer = start_coordinated_http_server(0, status=None, override_ctrl=None)
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        try:
            for path, method in (("/override/cpu", "POST"), ("/override/cpu/stop", "POST"), ("/status", "GET")):
                code, _ = self._http(
                    f"{base}{path}",
                    method=method,
                    body={} if method == "POST" else None,
                    headers={"Authorization": f"Bearer {TEST_TOKEN}"},
                )
                self.assertEqual(code, 404)
            code, hz = self._http(f"{base}/healthz")
            self.assertEqual(code, 200)
            self.assertEqual(hz, {"status": "ok"})
        finally:
            srv.shutdown()
            srv.server_close()

    def test_normal_cyclic_workload_preserved_and_clean_shutdown(self) -> None:
        stop_ev = threading.Event()
        holder: dict = {}
        args = argparse.Namespace(
            schedule="primary",
            offset_sec=125.0,  # inside low_cpu phase (120..270s)
            peer_url="http://127.0.0.1:8080",
            work_dir=tempfile.gettempdir(),
            disk_file_mb=1,
            port=0,
        )
        t_clock = [1000.0]
        usec = [500_000]

        def mock_stat() -> CgroupCpuStat:
            usec[0] += 5_000
            return CgroupCpuStat(usage_usec=usec[0])

        t = threading.Thread(
            target=run_coordinated_worker,
            kwargs={
                "args": args,
                "override_cfg": OverrideConfig(poll_interval_sec=0.05, min_dt_sec=0.01),
                "stat_reader": mock_stat,
                "token_provider": lambda: TEST_TOKEN,
                "start_io_workers": False,
                "external_stop_event": stop_ev,
                "on_started": holder.update,
                "mono_fn": lambda: t_clock[0],
            },
            daemon=True,
        )
        t.start()
        deadline = time.monotonic() + 3.0
        while "arbiter" not in holder and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertIn("arbiter", holder)

        try:
            time.sleep(0.05)
            # Normal schedule matches exact workload_engine phase & target without override
            expected_phase, expected_cycle, _ = workload_engine.get_phase_at_offset(
                workload_engine.SCHEDULES["primary"], 125.0
            )
            self.assertEqual(expected_phase.name, "low_cpu")
            with holder["status"].lock:
                self.assertEqual(holder["status"].phase, expected_phase.name)
                self.assertEqual(holder["status"].cycle, expected_cycle)
                self.assertGreater(holder["mem_holder"].allocated_mb, 0)

            # Activate brief override, advance synthetic time 20s, stop, verify schedule didn't reset!
            res = holder["override_ctrl"].start_override(
                OverrideRequest(target_cores=0.76, duration_sec=60.0, soft_backoff_cores=0.81, emergency_cores=0.85)
            )
            self.assertTrue(res["accepted"])
            t_clock[0] += 20.0
            holder["override_ctrl"].stop_override("test_done")
            self.assertEqual(holder["arbiter"].current_owner(), "SCHEDULE")

            # Elapsed is offset(125) + 20 = 145s (still in low_cpu cycle 0, not reset to idle_baseline=0s)
            time.sleep(0.05)
            with holder["status"].lock:
                self.assertEqual(holder["status"].phase, "low_cpu")
                self.assertEqual(holder["status"].cycle, 0)
        finally:
            stop_ev.set()
            t.join(timeout=2.5)
        self.assertFalse(t.is_alive())
        self.assertFalse(holder["cpu_worker"].is_alive())
        self.assertFalse(holder["override_ctrl"].is_alive())


if __name__ == "__main__":
    unittest.main()
