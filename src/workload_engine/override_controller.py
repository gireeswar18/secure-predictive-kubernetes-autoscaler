"""Coordinated CPU override controller for workload-engine (Stage 6 - Phase 3).

Preserves `src/workload_engine/workload_engine.py` as an untouched baseline
reference while wrapping `CpuWorker`, `StatusState`, HTTP endpoints, and the
cyclic `run_worker()` scheduler with:
  - Exclusive `CpuControlArbiter` ownership over the sole `CpuWorker` instance
  - `CoordinatedCpuWorker` subclass adding `time.thread_time_ns()` accounting
    and <=5ms slice-level cancellation/target preemption
  - `CpuOverrideController` (250ms feedback loop, baseline measurement before
    supplemental ramp, bounded velocity PI, anti-windup, 0.81c soft backoff,
    0.85c emergency threshold + fail-safe termination, CFS throttle backoff)
  - Authenticated, forwarding-hostile operator HTTP API (`POST /override/cpu`,
    `POST /override/cpu/stop`, extended `GET /status`) in worker mode only.

Uses Python 3.11 standard library only.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
import signal
import sys
import threading
import time
from typing import Any, Callable, Deque, Dict, Optional, Tuple
import urllib.parse

try:
    from src.workload_engine import workload_engine
except ImportError:  # pragma: no cover - container flat /app execution fallback
    import workload_engine  # type: ignore[no-redef]


FORWARDED_HEADERS = ("x-forwarded-for", "forwarded", "x-real-ip", "via")
MIN_OPERATOR_TOKEN_LEN = 32
DEFAULT_CGROUP_CPU_STAT_PATH = "/sys/fs/cgroup/cpu.stat"


def _utc_iso(ts_epoch: Optional[float] = None) -> str:
    dt = (
        datetime.fromtimestamp(ts_epoch, tz=timezone.utc)
        if ts_epoch is not None
        else datetime.now(timezone.utc)
    )
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class CgroupCpuStat:
    """Snapshot parsed from `/sys/fs/cgroup/cpu.stat`."""

    usage_usec: int
    nr_throttled: int = 0
    throttled_usec: int = 0


def read_cgroup_cpu_stat(path: str = DEFAULT_CGROUP_CPU_STAT_PATH) -> Optional[CgroupCpuStat]:
    """Read and validate cgroup v2 CPU stats; return None on missing/invalid data."""
    try:
        vals: Dict[str, int] = {}
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.strip().split()
                if len(parts) == 2:
                    vals[parts[0]] = int(parts[1])
        if "usage_usec" not in vals or vals["usage_usec"] < 0:
            return None
        nr_th = vals.get("nr_throttled", 0)
        th_usec = vals.get("throttled_usec", 0)
        if nr_th < 0 or th_usec < 0:
            return None
        return CgroupCpuStat(
            usage_usec=vals["usage_usec"],
            nr_throttled=nr_th,
            throttled_usec=th_usec,
        )
    except (OSError, ValueError):
        return None


@dataclass(frozen=True)
class WorkerCpuTelemetry:
    """Actual thread CPU accounting captured inside `CoordinatedCpuWorker.run()`."""

    requested_duty: float
    frame_sec: float
    cumulative_thread_cpu_ns: int
    sample_mono_ns: int
    actual_worker_cores: float


@dataclass(frozen=True)
class OverrideConfig:
    """Bounded control and fail-safe configuration for `CpuOverrideController`."""

    poll_interval_sec: float = 0.25
    min_dt_sec: float = 0.15
    override_frame_sec: float = 0.02
    normal_frame_sec: float = 0.05
    slice_sec: float = 0.005

    default_target_cores: float = 0.76
    min_target_cores: float = 0.10
    max_target_cores: float = 0.80
    default_soft_backoff_cores: float = 0.81
    default_emergency_cores: float = 0.85
    max_emergency_cores: float = 0.85

    min_duration_sec: float = 30.0
    default_duration_sec: float = 1080.0
    max_duration_sec: float = 2100.0

    # Tuned velocity PI + asymmetric slew-limit constants (verified in trace sims)
    kp: float = 0.35
    ki: float = 0.55
    ema_alpha: float = 0.50
    max_step_up: float = 0.05
    hard_worker_cap: float = 0.80
    initial_max_cores: float = 0.20
    initial_min_cores: float = 0.05
    phase_backoff_cores: float = 0.06

    # Fail-safe policy limits
    emergency_immediate_terminate_cores: float = 0.90
    emergency_consecutive_limit: int = 2
    emergency_window_limit: int = 3
    emergency_window_sec: float = 60.0
    throttle_window_limit: int = 8
    throttle_window_sec: float = 10.0
    max_invalid_samples: int = 3
    shutdown_join_timeout_sec: float = 1.5


@dataclass(frozen=True)
class OverrideRequest:
    """Validated parameters for an operator CPU override session."""

    target_cores: float
    duration_sec: float
    soft_backoff_cores: float
    emergency_cores: float
    reason: str = "operator_override"


class CoordinatedCpuWorker(workload_engine.CpuWorker):
    """Sole `CpuWorker` extended with `thread_time_ns()`, short frames, and arbiter guard.

    When `frame_sec == 0.05` (override inactive), CPU duty-cycle execution matches the
    untouched `workload_engine.CpuWorker` behavior while also updating actual thread CPU
    accounting inside `run()`. When `frame_sec` is shortened (e.g., `0.02s` during
    override), busy loops execute in `<= slice_sec` (`5ms`) micro-slices so emergency
    or target reductions take effect promptly.
    """

    def __init__(
        self,
        stop_event: threading.Event,
        frame_sec: float = 0.05,
        slice_sec: float = 0.005,
    ) -> None:
        super().__init__(stop_event=stop_event, frame_sec=frame_sec)
        self._slice_sec = max(0.001, min(float(slice_sec), 0.05))
        self._bound_token: Optional[object] = None
        self._thread_cpu_ns: int = 0
        self._sample_mono_ns: int = time.monotonic_ns()
        self._cpu_samples: Deque[Tuple[int, int]] = deque(maxlen=64)
        self._actual_worker_cores: float = 0.0

    def bind_owner(self, token: object) -> None:
        """Bind exclusive ownership to a `CpuControlArbiter` token."""
        with self._lock:
            if self._bound_token is not None and self._bound_token is not token:
                raise PermissionError("CpuWorker is already bound to another arbiter")
            self._bound_token = token

    def set_target_cores(self, target_cores: float, *, owner_token: Optional[object] = None) -> None:
        """Clamp target cores in [0.0, 1.0]; enforces arbiter token when bound."""
        clamped = max(0.0, min(float(target_cores), 1.0))
        if not math.isfinite(float(target_cores)):
            raise ValueError(f"target_cores must be finite, got {target_cores!r}")
        with self._lock:
            if self._bound_token is not None and owner_token is not self._bound_token:
                raise PermissionError("Only CpuControlArbiter may modify CpuWorker target")
            self._target_cores = clamped

    def set_frame_sec(self, frame_sec: float, *, owner_token: Optional[object] = None) -> None:
        """Adjust frame period atomically under lock; enforces arbiter token when bound."""
        bounded = max(0.005, min(float(frame_sec), 0.25))
        with self._lock:
            if self._bound_token is not None and owner_token is not self._bound_token:
                raise PermissionError("Only CpuControlArbiter may modify CpuWorker frame_sec")
            self.frame_sec = bounded

    def _record_thread_cpu_locked(self) -> None:
        now_cpu_ns = time.thread_time_ns()
        now_mono_ns = time.monotonic_ns()
        self._thread_cpu_ns = now_cpu_ns
        self._sample_mono_ns = now_mono_ns
        self._cpu_samples.append((now_mono_ns, now_cpu_ns))
        while len(self._cpu_samples) > 2 and (now_mono_ns - self._cpu_samples[1][0]) >= 250_000_000:
            self._cpu_samples.popleft()
        self._actual_worker_cores = self._compute_window_rate_locked(now_mono_ns)

    def _compute_window_rate_locked(self, ref_mono_ns: int) -> float:
        if len(self._cpu_samples) < 2:
            return 0.0
        # Choose oldest sample inside ~250ms-500ms averaging window to amortize OS timer ticks
        oldest_mono, oldest_cpu = self._cpu_samples[0]
        newest_mono, newest_cpu = self._cpu_samples[-1]
        for s_mono, s_cpu in self._cpu_samples:
            if (newest_mono - s_mono) >= 150_000_000:
                oldest_mono, oldest_cpu = s_mono, s_cpu
            else:
                break
        # Include elapsed wall time up to ref_mono_ns when idle so rate decays promptly at target=0
        end_mono = max(newest_mono, ref_mono_ns) if self._target_cores <= 0.005 else newest_mono
        dt_wall = end_mono - oldest_mono
        d_cpu = newest_cpu - oldest_cpu
        if dt_wall < 100_000_000 or d_cpu < 0:
            return 0.0
        # Single OS thread cannot execute more than 1.0 core over a sampling window
        return max(0.0, min(1.0, d_cpu / float(dt_wall)))

    def get_cpu_telemetry(self) -> WorkerCpuTelemetry:
        """Return actual `thread_time_ns()` worker CPU separately from requested duty."""
        with self._lock:
            rate = self._compute_window_rate_locked(time.monotonic_ns())
            return WorkerCpuTelemetry(
                requested_duty=round(self._target_cores, 6),
                frame_sec=self.frame_sec,
                cumulative_thread_cpu_ns=self._thread_cpu_ns,
                sample_mono_ns=self._sample_mono_ns,
                actual_worker_cores=round(rate, 6),
            )

    def run(self) -> None:
        """Duty-cycled loop with `<= slice_sec` responsiveness & `thread_time_ns()` tracking."""
        acc = 1.0001
        with self._lock:
            self._record_thread_cpu_locked()

        while not self.stop_event.is_set():
            with self._lock:
                duty = self._target_cores
                frame_sec = self.frame_sec
                slice_sec = self._slice_sec

            if duty <= 0.005:
                with self._lock:
                    self._record_thread_cpu_locked()
                self.stop_event.wait(frame_sec)
                continue

            frame_start = time.monotonic()
            busy_sec = frame_sec * duty
            deadline = frame_start + busy_sec

            while not self.stop_event.is_set():
                now = time.monotonic()
                if now >= deadline:
                    break
                slice_end = min(deadline, now + slice_sec)
                while time.monotonic() < slice_end:
                    # Deterministic CPU work without memory churn
                    for _ in range(250):
                        acc = math.sin(acc) * math.cos(acc) + 1.0001

                # Mid-frame target re-evaluation for rapid stop / step-down response
                with self._lock:
                    latest_duty = self._target_cores
                    latest_frame = self.frame_sec
                if latest_duty <= 0.005:
                    break
                if latest_duty < duty:
                    deadline = min(deadline, frame_start + latest_frame * latest_duty)

            with self._lock:
                self._record_thread_cpu_locked()

            elapsed = time.monotonic() - frame_start
            sleep_sec = max(0.0, frame_sec - elapsed)
            if sleep_sec > 0.0 and not self.stop_event.is_set():
                self.stop_event.wait(sleep_sec)


class CpuControlArbiter:
    """Authoritative lock & ownership coordinator for the sole `CpuWorker` instance.

    Exactly one owner at a time (`"SCHEDULE"` or `"OVERRIDE"`) may modify the CPU worker
    target, eliminating competing writes between `run_worker()` and `CpuOverrideController`.
    """

    def __init__(self, worker: CoordinatedCpuWorker, cfg: Optional[OverrideConfig] = None) -> None:
        self._worker = worker
        self._cfg = cfg or OverrideConfig()
        self._token = object()
        self._worker.bind_owner(self._token)
        self._lock = threading.Lock()
        self._owner: str = "SCHEDULE"
        self._latest_scheduled_cpu_target: float = 0.0
        self._latest_scheduled_phase: str = "initializing"
        self._ownership_transitions: int = 0
        self._rejected_writes: int = 0

    @property
    def worker(self) -> CoordinatedCpuWorker:
        return self._worker

    def current_owner(self) -> str:
        with self._lock:
            return self._owner

    def is_override_active(self) -> bool:
        with self._lock:
            return self._owner == "OVERRIDE"

    def latest_scheduled_phase(self) -> str:
        with self._lock:
            return self._latest_scheduled_phase

    def latest_scheduled_target(self) -> float:
        with self._lock:
            return self._latest_scheduled_cpu_target

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "owner": self._owner,
                "latest_scheduled_cpu_target": self._latest_scheduled_cpu_target,
                "latest_scheduled_phase": self._latest_scheduled_phase,
                "ownership_transitions": self._ownership_transitions,
                "rejected_writes": self._rejected_writes,
            }

    def apply_scheduled_target(self, target_cores: float, phase_name: str = "") -> bool:
        """Record latest scheduled target; write to worker only if `SCHEDULE` owns it."""
        with self._lock:
            self._latest_scheduled_cpu_target = max(0.0, min(float(target_cores), 1.0))
            if phase_name:
                self._latest_scheduled_phase = phase_name
            if self._owner != "SCHEDULE":
                self._rejected_writes += 1
                return False
            self._worker.set_target_cores(self._latest_scheduled_cpu_target, owner_token=self._token)
            return True

    def acquire_override(self) -> bool:
        """Transfer ownership atomically from `SCHEDULE` to `OVERRIDE` with baseline zero load."""
        with self._lock:
            if self._owner != "SCHEDULE":
                return False
            self._owner = "OVERRIDE"
            self._ownership_transitions += 1
            self._worker.set_frame_sec(self._cfg.override_frame_sec, owner_token=self._token)
            # Zero supplemental worker load so baseline cgroup CPU can be measured cleanly
            self._worker.set_target_cores(0.0, owner_token=self._token)
            return True

    def apply_override_target(self, target_cores: float) -> bool:
        """Write supplemental target only while `OVERRIDE` holds exclusive ownership."""
        with self._lock:
            if self._owner != "OVERRIDE":
                self._rejected_writes += 1
                return False
            self._worker.set_target_cores(target_cores, owner_token=self._token)
            return True

    def release_to_schedule(self, *, restore_scheduled: bool = True) -> float:
        """Transfer ownership atomically back to `SCHEDULE` and restore scheduled target."""
        with self._lock:
            restored = self._latest_scheduled_cpu_target if restore_scheduled else 0.0
            if self._owner != "OVERRIDE":
                return restored
            self._worker.set_frame_sec(self._cfg.normal_frame_sec, owner_token=self._token)
            self._worker.set_target_cores(restored, owner_token=self._token)
            self._owner = "SCHEDULE"
            self._ownership_transitions += 1
            return restored


def validate_override_payload(payload: Any, cfg: OverrideConfig) -> OverrideRequest:
    """Strictly validate `POST /override/cpu` request JSON against bounds."""
    if not isinstance(payload, dict):
        raise ValueError("JSON object body is required")

    target_raw = payload.get("target_cores", cfg.default_target_cores)
    duration_raw = payload.get("duration_sec", cfg.default_duration_sec)
    soft_raw = payload.get("soft_backoff_cores", cfg.default_soft_backoff_cores)
    emerg_raw = payload.get("emergency_cores", payload.get("ceiling_cores", cfg.default_emergency_cores))
    reason_raw = payload.get("reason", "operator_override")

    try:
        target = float(target_raw)
        duration = float(duration_raw)
        soft = float(soft_raw)
        emerg = float(emerg_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Numeric override field invalid: {exc}") from exc

    for name, val in (
        ("target_cores", target),
        ("duration_sec", duration),
        ("soft_backoff_cores", soft),
        ("emergency_cores", emerg),
    ):
        if not math.isfinite(val):
            raise ValueError(f"{name} must be finite")

    if not (cfg.min_target_cores <= target <= cfg.max_target_cores):
        raise ValueError(
            f"target_cores must be in [{cfg.min_target_cores}, {cfg.max_target_cores}]"
        )
    if not (cfg.min_duration_sec <= duration <= cfg.max_duration_sec):
        raise ValueError(
            f"duration_sec must be in [{cfg.min_duration_sec}, {cfg.max_duration_sec}]"
        )
    if not (target < soft < emerg <= cfg.max_emergency_cores):
        raise ValueError(
            f"Must satisfy target_cores < soft_backoff_cores < emergency_cores <= {cfg.max_emergency_cores}"
        )
    if not isinstance(reason_raw, str) or not reason_raw.strip() or len(reason_raw.strip()) > 128:
        raise ValueError("reason must be a non-empty string <= 128 characters")

    return OverrideRequest(
        target_cores=round(target, 4),
        duration_sec=round(duration, 2),
        soft_backoff_cores=round(soft, 4),
        emergency_cores=round(emerg, 4),
        reason=reason_raw.strip(),
    )


class OverrideAlreadyActiveError(RuntimeError):
    """Raised when `POST /override/cpu` is attempted while another override is active."""


class CpuOverrideController(threading.Thread):
    """Closed-loop 250ms CPU override controller governed by `CpuControlArbiter`."""

    def __init__(
        self,
        arbiter: CpuControlArbiter,
        stop_event: threading.Event,
        status_state: Optional[workload_engine.StatusState] = None,
        cfg: Optional[OverrideConfig] = None,
        stat_reader: Callable[[], Optional[CgroupCpuStat]] = read_cgroup_cpu_stat,
        mono_fn: Callable[[], float] = time.monotonic,
        wall_fn: Callable[[], float] = time.time,
    ) -> None:
        super().__init__(daemon=True, name="cpu-override-controller")
        self._arbiter = arbiter
        self._global_stop = stop_event
        self._status_state = status_state
        self._cfg = cfg or OverrideConfig()
        self._stat_reader = stat_reader
        self._mono_fn = mono_fn
        self._wall_fn = wall_fn

        self._lock = threading.Lock()
        self._wake_event = threading.Event()
        self._session_cancel = threading.Event()

        self._state: str = "INACTIVE"
        self._override_id: Optional[str] = None
        self._active_req: Optional[OverrideRequest] = None
        self._started_at_iso: Optional[str] = None
        self._expires_at_iso: Optional[str] = None
        self._started_mono: float = 0.0
        self._expires_mono: float = 0.0

        self._safety_status: str = "OK"
        self._last_termination_reason: Optional[str] = None
        self._observed_cgroup_cores: float = 0.0
        self._ema_cgroup_cores: float = 0.0
        self._baseline_cores: Optional[float] = None
        self._commanded_worker_duty: float = 0.0
        self._max_observed_cores: float = 0.0
        self._emergency_hits: int = 0
        self._consecutive_emergency_hits: int = 0
        self._soft_backoff_hits: int = 0
        self._throttle_events: int = 0
        self._invalid_samples: int = 0
        self._ticks_executed: int = 0
        self._session_history: Deque[Dict[str, Any]] = deque(maxlen=20)
        self._session_done = threading.Event()
        self._session_done.set()

    def is_active(self) -> bool:
        with self._lock:
            return self._state in ("STARTING", "ACTIVE", "STOPPING")

    def start_override(self, req: OverrideRequest) -> Dict[str, Any]:
        """Acquire arbiter ownership and wake the controller thread for one bounded session."""
        with self._lock:
            if self._state in ("STARTING", "ACTIVE", "STOPPING"):
                raise OverrideAlreadyActiveError("An override session is already active")
            if self._global_stop.is_set():
                raise RuntimeError("Worker is shutting down")
            if not self._arbiter.acquire_override():
                raise OverrideAlreadyActiveError("Arbiter ownership unavailable")

            now_mono = self._mono_fn()
            now_wall = self._wall_fn()
            ovr_id = f"ovr-{int(now_wall)}-{int((now_mono % 1000) * 1000)}"

            self._override_id = ovr_id
            self._active_req = req
            self._state = "STARTING"
            self._started_mono = now_mono
            self._expires_mono = now_mono + req.duration_sec
            self._started_at_iso = _utc_iso(now_wall)
            self._expires_at_iso = _utc_iso(now_wall + req.duration_sec)
            self._safety_status = "BASELINE_SAMPLING"
            self._last_termination_reason = None
            self._observed_cgroup_cores = 0.0
            self._ema_cgroup_cores = 0.0
            self._baseline_cores = None
            self._commanded_worker_duty = 0.0
            self._max_observed_cores = 0.0
            self._emergency_hits = 0
            self._consecutive_emergency_hits = 0
            self._soft_backoff_hits = 0
            self._throttle_events = 0
            self._invalid_samples = 0
            self._ticks_executed = 0

            self._session_cancel.clear()
            self._session_done.clear()
            self._wake_event.set()

            return {
                "accepted": True,
                "state": self._state,
                "override_id": ovr_id,
                "target_cores": req.target_cores,
                "soft_backoff_cores": req.soft_backoff_cores,
                "emergency_cores": req.emergency_cores,
                "duration_sec": req.duration_sec,
                "started_at_utc": self._started_at_iso,
                "expires_at_utc": self._expires_at_iso,
            }

    def stop_override(self, reason: str = "manual_stop", *, wait_timeout: float = 1.5) -> Dict[str, Any]:
        """Signal immediate override termination and await safe scheduler restoration."""
        with self._lock:
            was_active = self._state in ("STARTING", "ACTIVE", "STOPPING")
            if was_active:
                self._state = "STOPPING"
                self._last_termination_reason = reason
                self._session_cancel.set()
                self._wake_event.set()
        if was_active:
            self._session_done.wait(timeout=wait_timeout)
        snap = self.snapshot()
        return {
            "stopped": True,
            "was_active": was_active,
            "stop_reason": snap["last_termination_reason"] or reason,
            "stopped_at_utc": _utc_iso(self._wall_fn()),
            "max_observed_cores": snap["max_observed_cores"],
            "emergency_hits": snap["emergency_hits"],
            "soft_backoff_hits": snap["soft_backoff_hits"],
            "throttle_events_during_override": snap["throttle_events"],
            "owner": snap["arbiter_owner"],
        }

    def shutdown(self) -> None:
        """Stop any active override and exit controller thread cleanly."""
        self.stop_override(reason="process_shutdown", wait_timeout=self._cfg.shutdown_join_timeout_sec)
        self._wake_event.set()

    def snapshot(self) -> Dict[str, Any]:
        """Thread-safe telemetry snapshot for `GET /status` (zero secrets)."""
        worker_tel = self._arbiter.worker.get_cpu_telemetry()
        arb_stats = self._arbiter.stats()
        with self._lock:
            active = self._state in ("STARTING", "ACTIVE", "STOPPING")
            remaining = max(0.0, self._expires_mono - self._mono_fn()) if active else 0.0
            req = self._active_req
            # Separate actual worker CPU from estimated background without feeding back into control
            est_bg = max(0.0, self._ema_cgroup_cores - worker_tel.actual_worker_cores) if active else 0.0
            return {
                "active": active,
                "state": self._state,
                "override_id": self._override_id,
                "target_cores": req.target_cores if req else None,
                "soft_backoff_cores": req.soft_backoff_cores if req else None,
                "emergency_cores": req.emergency_cores if req else None,
                "requested_worker_duty": worker_tel.requested_duty,
                "actual_worker_cores": worker_tel.actual_worker_cores,
                "worker_thread_cpu_ns": worker_tel.cumulative_thread_cpu_ns,
                "observed_cgroup_cores": round(self._observed_cgroup_cores, 6),
                "ema_cgroup_cores": round(self._ema_cgroup_cores, 6),
                "estimated_background_cores": round(est_bg, 6),
                "baseline_cores": self._baseline_cores,
                "max_observed_cores": round(self._max_observed_cores, 6),
                "remaining_sec": round(remaining, 2),
                "started_at_utc": self._started_at_iso,
                "expires_at_utc": self._expires_at_iso,
                "safety_status": self._safety_status,
                "emergency_hits": self._emergency_hits,
                "consecutive_emergency_hits": self._consecutive_emergency_hits,
                "soft_backoff_hits": self._soft_backoff_hits,
                "throttle_events": self._throttle_events,
                "invalid_samples": self._invalid_samples,
                "ticks_executed": self._ticks_executed,
                "last_termination_reason": self._last_termination_reason,
                "arbiter_owner": arb_stats["owner"],
                "ownership_transitions": arb_stats["ownership_transitions"],
                "rejected_writes": arb_stats["rejected_writes"],
            }

    def run(self) -> None:
        while not self._global_stop.is_set():
            self._wake_event.wait(timeout=0.5)
            self._wake_event.clear()
            if self._global_stop.is_set():
                break
            if self.is_active():
                self._execute_session()

    def _wait_step(self, delay_sec: float) -> bool:
        """Sleep `delay_sec`, returning True immediately if cancelled or shutting down."""
        deadline = self._mono_fn() + max(0.0, delay_sec)
        while not self._global_stop.is_set() and not self._session_cancel.is_set():
            rem = deadline - self._mono_fn()
            if rem <= 0.0:
                return False
            # Poll cancel/stop smoothly with short monotonic sleeps
            if self._session_cancel.wait(min(rem, 0.05)) or self._global_stop.is_set():
                return True
        return True

    def _current_phase_name(self) -> str:
        if self._status_state is not None:
            with self._status_state.lock:
                return str(self._status_state.phase)
        return self._arbiter.latest_scheduled_phase()

    def _finish_session(self, reason: str, safety_status: str, *, emergency_zero_first: bool = False) -> None:
        if emergency_zero_first:
            self._arbiter.apply_override_target(0.0)
        restored = self._arbiter.release_to_schedule(restore_scheduled=True)
        with self._lock:
            self._state = "INACTIVE"
            self._last_termination_reason = self._last_termination_reason or reason
            self._safety_status = safety_status
            self._commanded_worker_duty = 0.0
            self._session_history.append(
                {
                    "override_id": self._override_id,
                    "ended_at_utc": _utc_iso(self._wall_fn()),
                    "reason": self._last_termination_reason,
                    "safety_status": safety_status,
                    "restored_scheduled_cpu_target": restored,
                    "max_observed_cores": round(self._max_observed_cores, 6),
                    "emergency_hits": self._emergency_hits,
                    "throttle_events": self._throttle_events,
                }
            )
            self._session_done.set()

    def _execute_session(self) -> None:
        cfg = self._cfg
        with self._lock:
            req = self._active_req
            expires_mono = self._expires_mono
        if req is None:
            self._finish_session("missing_request", "ERROR")
            return

        term_reason = "completed"
        term_safety = "OK"
        emergency_zero_first = False

        try:
            # --- Phase 1: Measure clean cgroup baseline with worker_target=0.0 before ramping ---
            self._arbiter.apply_override_target(0.0)
            prev_stat: Optional[CgroupCpuStat] = None
            prev_mono: float = 0.0
            baseline_obs: Optional[float] = None
            invalid_init = 0

            while not self._global_stop.is_set() and not self._session_cancel.is_set():
                if self._mono_fn() >= expires_mono:
                    term_reason = "expired"
                    return
                s0 = self._stat_reader()
                t0 = self._mono_fn()
                if self._wait_step(cfg.poll_interval_sec):
                    term_reason = "manual_stop" if self._session_cancel.is_set() else "process_shutdown"
                    return
                s1 = self._stat_reader()
                t1 = self._mono_fn()
                dt = t1 - t0
                if s0 is None or s1 is None or dt < cfg.min_dt_sec or s1.usage_usec < s0.usage_usec:
                    invalid_init += 1
                    with self._lock:
                        self._invalid_samples = invalid_init
                    if invalid_init >= cfg.max_invalid_samples:
                        term_reason = "invalid_cgroup_telemetry"
                        term_safety = "TERMINATED_INVALID_TELEMETRY"
                        return
                    continue
                baseline_obs = (s1.usage_usec - s0.usage_usec) / (dt * 1_000_000.0)
                prev_stat = s1
                prev_mono = t1
                break

            if baseline_obs is None or prev_stat is None:
                term_reason = "invalid_cgroup_telemetry"
                term_safety = "TERMINATED_INVALID_TELEMETRY"
                return

            if baseline_obs >= req.emergency_cores:
                with self._lock:
                    self._baseline_cores = round(baseline_obs, 6)
                    self._observed_cgroup_cores = baseline_obs
                    self._max_observed_cores = max(self._max_observed_cores, baseline_obs)
                    self._emergency_hits += 1
                    self._consecutive_emergency_hits += 1
                term_reason = "emergency_threshold_breached_at_baseline"
                term_safety = "TERMINATED_EMERGENCY"
                emergency_zero_first = True
                return

            # Start from conservative worker target derived strictly from measured baseline (never scheduled target)
            worker_cap = min(
                cfg.hard_worker_cap,
                req.soft_backoff_cores - 0.01,
                req.emergency_cores - 0.05,
            )
            ema_total = baseline_obs
            prev_err = req.target_cores - ema_total
            u_cmd = min(
                cfg.initial_max_cores,
                max(cfg.initial_min_cores, 0.25 * max(0.0, req.target_cores - baseline_obs)),
            )
            u_cmd = min(u_cmd, worker_cap)

            with self._lock:
                self._state = "ACTIVE"
                self._safety_status = "OK"
                self._baseline_cores = round(baseline_obs, 6)
                self._observed_cgroup_cores = baseline_obs
                self._ema_cgroup_cores = ema_total
                self._max_observed_cores = max(self._max_observed_cores, baseline_obs)
                self._commanded_worker_duty = u_cmd

            if not self._arbiter.apply_override_target(u_cmd):
                term_reason = "ownership_lost"
                term_safety = "ERROR"
                return

            prev_phase = self._current_phase_name()
            emergency_timestamps: Deque[float] = deque()
            throttle_timestamps: Deque[float] = deque()

            # --- Phase 2: 250ms Closed-Loop Velocity PI + Safety Envelope ---
            while not self._global_stop.is_set() and not self._session_cancel.is_set():
                if self._mono_fn() >= expires_mono:
                    term_reason = "expired"
                    term_safety = "RECOVERED_AFTER_EMERGENCY" if self._emergency_hits > 0 else "OK"
                    return
                if self._wait_step(cfg.poll_interval_sec):
                    term_reason = "manual_stop" if self._session_cancel.is_set() else "process_shutdown"
                    term_safety = "RECOVERED_AFTER_EMERGENCY" if self._emergency_hits > 0 else "OK"
                    return

                cur_mono = self._mono_fn()
                stat = self._stat_reader()
                dt = cur_mono - prev_mono

                if stat is None or dt < cfg.min_dt_sec or stat.usage_usec < prev_stat.usage_usec:
                    with self._lock:
                        self._invalid_samples += 1
                        inv = self._invalid_samples
                        self._safety_status = "INVALID_TELEMETRY"
                    self._arbiter.apply_override_target(0.0)
                    u_cmd = 0.0
                    if inv >= cfg.max_invalid_samples:
                        term_reason = "invalid_cgroup_telemetry"
                        term_safety = "TERMINATED_INVALID_TELEMETRY"
                        emergency_zero_first = True
                        return
                    prev_mono = cur_mono
                    continue

                obs_total = (stat.usage_usec - prev_stat.usage_usec) / (dt * 1_000_000.0)
                d_throttled = max(0, stat.nr_throttled - prev_stat.nr_throttled)
                prev_stat = stat
                prev_mono = cur_mono

                # Phase-transition feed-forward hint for non-CPU I/O bursts
                cur_phase = self._current_phase_name()
                if cur_phase != prev_phase:
                    if cur_phase in ("network_intensive", "disk_rw_intensive", "mixed_heavy"):
                        u_cmd = max(0.0, u_cmd - cfg.phase_backoff_cores)
                    prev_phase = cur_phase

                # Emergency response: raw unsmoothed obs_total >= emergency_cores
                if obs_total >= req.emergency_cores:
                    self._arbiter.apply_override_target(0.0)
                    u_cmd = 0.0
                    ema_total = obs_total
                    prev_err = req.target_cores - ema_total
                    emergency_timestamps.append(cur_mono)
                    while emergency_timestamps and (cur_mono - emergency_timestamps[0]) > cfg.emergency_window_sec:
                        emergency_timestamps.popleft()

                    with self._lock:
                        self._invalid_samples = 0
                        self._ticks_executed += 1
                        self._observed_cgroup_cores = obs_total
                        self._ema_cgroup_cores = ema_total
                        self._max_observed_cores = max(self._max_observed_cores, obs_total)
                        self._emergency_hits += 1
                        self._consecutive_emergency_hits += 1
                        self._commanded_worker_duty = 0.0
                        self._safety_status = "EMERGENCY_ZEROED"
                        consec = self._consecutive_emergency_hits

                    if obs_total >= cfg.emergency_immediate_terminate_cores:
                        term_reason = "emergency_severe_spike_breached"
                        term_safety = "TERMINATED_EMERGENCY"
                        emergency_zero_first = True
                        return
                    if consec >= cfg.emergency_consecutive_limit or len(emergency_timestamps) >= cfg.emergency_window_limit:
                        term_reason = "emergency_threshold_breached"
                        term_safety = "TERMINATED_EMERGENCY"
                        emergency_zero_first = True
                        return
                    continue

                throttled_now = d_throttled > 0
                in_soft = obs_total >= req.soft_backoff_cores

                if throttled_now:
                    throttle_timestamps.append(cur_mono)
                    while throttle_timestamps and (cur_mono - throttle_timestamps[0]) > cfg.throttle_window_sec:
                        throttle_timestamps.popleft()
                    factor = 0.70 if d_throttled <= 2 else 0.40
                    u_next = max(0.0, u_cmd * factor)
                else:
                    ema_total = cfg.ema_alpha * obs_total + (1.0 - cfg.ema_alpha) * ema_total
                    err = req.target_cores - ema_total
                    du = cfg.kp * (err - prev_err) + (cfg.ki * dt * err)
                    # Conditional anti-windup: freeze upward changes when saturated or in soft backoff
                    if (in_soft or u_cmd >= worker_cap) and du > 0.0:
                        du = 0.0
                    u_next = max(0.0, min(worker_cap, u_cmd + du))
                    prev_err = err

                if in_soft:
                    span = max(1e-6, req.emergency_cores - req.soft_backoff_cores)
                    scale = max(0.0, (req.emergency_cores - obs_total) / span)
                    u_next = min(u_next, u_cmd * scale)

                # Asymmetric slew-rate limiter (gradual ramp up, instant step down)
                u_cmd = min(u_next, u_cmd + cfg.max_step_up) if u_next > u_cmd else u_next

                with self._lock:
                    self._invalid_samples = 0
                    self._ticks_executed += 1
                    self._consecutive_emergency_hits = 0
                    self._observed_cgroup_cores = obs_total
                    self._ema_cgroup_cores = ema_total
                    self._max_observed_cores = max(self._max_observed_cores, obs_total)
                    if in_soft:
                        self._soft_backoff_hits += 1
                    if throttled_now:
                        self._throttle_events += 1
                    self._commanded_worker_duty = u_cmd
                    if throttled_now:
                        safety_label = "THROTTLED_BACKOFF"
                    elif in_soft:
                        safety_label = "SOFT_BACKOFF"
                    elif self._emergency_hits > 0:
                        safety_label = "RECOVERED_AFTER_EMERGENCY"
                    else:
                        safety_label = "OK"
                    self._safety_status = safety_label

                if throttled_now and len(throttle_timestamps) >= cfg.throttle_window_limit:
                    self._arbiter.apply_override_target(0.0)
                    term_reason = "excessive_cfs_throttling"
                    term_safety = "TERMINATED_THROTTLING"
                    emergency_zero_first = True
                    return

                if not self._arbiter.apply_override_target(u_cmd):
                    term_reason = "ownership_lost"
                    term_safety = "ERROR"
                    return
        except Exception as exc:  # pragma: no cover - defensive fail-safe
            term_reason = f"controller_exception:{type(exc).__name__}"
            term_safety = "TERMINATED_EXCEPTION"
            emergency_zero_first = True
        finally:
            self._finish_session(term_reason, term_safety, emergency_zero_first=emergency_zero_first)


def authorize_override_request(
    client_ip: str,
    headers: Any,
    *,
    expected_token: Optional[str],
    allow_remote_operator: bool = False,
) -> Tuple[bool, int, str]:
    """Authenticate `POST /override/*` calls without leaking tokens."""
    norm_headers = {str(k).lower(): str(v) for k, v in headers.items()} if hasattr(headers, "items") else {}
    for h_name in FORWARDED_HEADERS:
        if norm_headers.get(h_name):
            return False, 403, "forwarded_requests_rejected"

    if not allow_remote_operator and client_ip not in ("127.0.0.1", "::1"):
        return False, 403, "loopback_origin_required"

    if not expected_token or len(expected_token) < MIN_OPERATOR_TOKEN_LEN:
        return False, 503, "override_auth_not_configured"

    auth_header = norm_headers.get("authorization", "")
    if not isinstance(auth_header, str) or not auth_header.startswith("Bearer "):
        return False, 401, "missing_bearer_token"

    supplied = auth_header[7:]
    if not hmac.compare_digest(supplied.encode("utf-8"), expected_token.encode("utf-8")):
        return False, 401, "invalid_bearer_token"

    return True, 200, "authorized"


def start_coordinated_http_server(
    port: int,
    *,
    status: Optional[workload_engine.StatusState] = None,
    override_ctrl: Optional[CpuOverrideController] = None,
    token_provider: Optional[Callable[[], Optional[str]]] = None,
    allow_remote_operator: bool = False,
) -> ThreadingHTTPServer:
    """Start HTTP endpoint preserving baseline routes plus operator-guarded override routes."""
    payload_chunk = b"P" * (64 * 1024)
    get_token = token_provider or (lambda: os.getenv("WORKLOAD_OVERRIDE_TOKEN", ""))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def _write_json(self, status_code: int, payload: Dict[str, Any]) -> None:
            body = (json.dumps(payload) + "\n").encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _drain_small_body(self, max_bytes: int = 16384) -> bytes:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return b""
            if length <= 0 or length > max_bytes:
                return b""
            return self.rfile.read(length)

        def _write_404(self) -> None:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/healthz":
                self._write_json(200, {"status": "ok"})
                return

            if parsed.path == "/status" and status is not None:
                with status.lock:
                    data: Dict[str, Any] = {
                        "schedule": status.schedule_name,
                        "phase": status.phase,
                        "cycle": status.cycle,
                        "cpu_target_cores": status.cpu_target,
                        "mem_target_mb": status.mem_mb,
                        "net_in_kbps": status.net_in_kbps,
                        "net_out_kbps": status.net_out_kbps,
                        "disk_write_mbps": status.disk_write_mbps,
                        "disk_read_mbps": status.disk_read_mbps,
                        "updated_at": status.updated_at,
                    }
                if override_ctrl is not None:
                    data["override"] = override_ctrl.snapshot()
                self._write_json(200, data)
                return

            if parsed.path == "/download":
                qs = urllib.parse.parse_qs(parsed.query)
                try:
                    n_bytes = int(qs.get("bytes", ["65536"])[0])
                except ValueError:
                    n_bytes = 65536
                n_bytes = max(1, min(n_bytes, 16 * workload_engine.MB))
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(n_bytes))
                self.end_headers()
                remaining = n_bytes
                acc = 0.5
                while remaining > 0:
                    take = min(len(payload_chunk), remaining)
                    self.wfile.write(payload_chunk[:take])
                    remaining -= take
                    acc = math.sin(acc) + 0.1
                return

            self._write_404()

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/upload":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    length = 0
                remaining = max(0, min(length, 16 * workload_engine.MB))
                while remaining > 0:
                    chunk = self.rfile.read(min(65536, remaining))
                    if not chunk:
                        break
                    remaining -= len(chunk)
                self._write_json(200, {"received": True})
                return

            if parsed.path in ("/override/cpu", "/override/cpu/stop"):
                # Peer mode guard: never expose override endpoints without worker override controller
                if override_ctrl is None or status is None:
                    self._drain_small_body()
                    self._write_404()
                    return

                ok, code, auth_err = authorize_override_request(
                    self.client_address[0],
                    self.headers,
                    expected_token=get_token(),
                    allow_remote_operator=allow_remote_operator,
                )
                if not ok:
                    self._drain_small_body()
                    self._write_json(code, {"error": auth_err})
                    return

                if parsed.path == "/override/cpu/stop":
                    self._drain_small_body()
                    res = override_ctrl.stop_override("manual_stop")
                    self._write_json(200, res)
                    return

                # POST /override/cpu
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._write_json(400, {"error": "invalid_content_length"})
                    return
                if length <= 0 or length > 16384:
                    self._write_json(400, {"error": "invalid_payload_size"})
                    return
                raw = self.rfile.read(length)
                try:
                    body = json.loads(raw.decode("utf-8"))
                    req = validate_override_payload(body, override_ctrl._cfg)
                except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                    self._write_json(400, {"error": f"validation_failed: {exc}"})
                    return

                try:
                    started = override_ctrl.start_override(req)
                except OverrideAlreadyActiveError as exc:
                    self._write_json(409, {"error": str(exc)})
                    return
                except RuntimeError as exc:
                    self._write_json(503, {"error": str(exc)})
                    return

                self._write_json(200, started)
                return

            self._write_404()

    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    t = threading.Thread(target=server.serve_forever, daemon=True, name="http-server")
    t.start()
    return server


def run_coordinated_worker(
    args: argparse.Namespace,
    *,
    override_cfg: Optional[OverrideConfig] = None,
    stat_reader: Callable[[], Optional[CgroupCpuStat]] = read_cgroup_cpu_stat,
    token_provider: Optional[Callable[[], Optional[str]]] = None,
    start_io_workers: bool = True,
    external_stop_event: Optional[threading.Event] = None,
    on_started: Optional[Callable[[Dict[str, Any]], None]] = None,
    mono_fn: Callable[[], float] = time.monotonic,
) -> None:
    """Run the cyclic workload schedule with coordinated optional CPU override."""
    schedule = workload_engine.SCHEDULES[args.schedule]
    stop_event = external_stop_event or threading.Event()
    status = workload_engine.StatusState(args.schedule)
    cfg = override_cfg or OverrideConfig()

    if threading.current_thread() is threading.main_thread():
        def _handle_sig(_signum: int, _frame: Any) -> None:
            stop_event.set()

        signal.signal(signal.SIGTERM, _handle_sig)
        signal.signal(signal.SIGINT, _handle_sig)

    mem_holder = workload_engine.MemoryHolder()
    cpu_worker = CoordinatedCpuWorker(stop_event, frame_sec=cfg.normal_frame_sec, slice_sec=cfg.slice_sec)
    arbiter = CpuControlArbiter(cpu_worker, cfg=cfg)
    override_ctrl = CpuOverrideController(
        arbiter=arbiter,
        stop_event=stop_event,
        status_state=status,
        cfg=cfg,
        stat_reader=stat_reader,
    )
    disk_worker = workload_engine.DiskWorker(args.work_dir, stop_event, file_size_mb=args.disk_file_mb)
    net_worker = workload_engine.NetworkWorker(args.peer_url, stop_event)
    http_server = start_coordinated_http_server(
        args.port,
        status=status,
        override_ctrl=override_ctrl,
        token_provider=token_provider,
    )

    # Ordered startup: workers + parked override controller before schedule loop
    cpu_worker.start()
    override_ctrl.start()
    if start_io_workers:
        disk_worker.start()
        net_worker.start()

    start_mono = mono_fn()
    last_phase_key = None
    step_counter = 0

    if on_started is not None:
        on_started(
            {
                "port": http_server.server_address[1],
                "arbiter": arbiter,
                "override_ctrl": override_ctrl,
                "cpu_worker": cpu_worker,
                "mem_holder": mem_holder,
                "disk_worker": disk_worker,
                "net_worker": net_worker,
                "status": status,
                "stop_event": stop_event,
                "start_mono": start_mono,
            }
        )

    print(
        f"[workload-engine] Started coordinated worker schedule={args.schedule} offset={args.offset_sec}s "
        f"peer={args.peer_url} work_dir={args.work_dir}",
        flush=True,
    )

    try:
        while not stop_event.is_set():
            elapsed = (mono_fn() - start_mono) + args.offset_sec
            phase, cycle_idx, phase_elapsed = workload_engine.get_phase_at_offset(schedule, elapsed)
            phase_key = (cycle_idx, phase.name)

            if "idle" in phase.name or "recovery" in phase.name:
                mod = 1.0
            else:
                mod = 1.0 + 0.12 * math.sin(2.0 * math.pi * phase_elapsed / max(30.0, phase.duration_sec))

            cpu_target = min(0.92, max(0.01, phase.cpu_target_cores * mod))
            mem_target = phase.mem_target_mb
            net_in = phase.net_in_kbps * mod
            net_out = phase.net_out_kbps * mod
            disk_w = phase.disk_write_mbps * mod
            disk_r = phase.disk_read_mbps * mod

            # Exclusively update CPU through arbiter; returns False without writing while override active
            arbiter.apply_scheduled_target(cpu_target, phase_name=phase.name)

            # Non-CPU schedules remain completely preserved during both normal & override states
            mem_holder.set_target_mb(mem_target)
            mem_holder.refresh_touch(step_counter)
            net_worker.set_targets(net_in, net_out)
            disk_worker.set_targets(disk_w, disk_r)

            ovr_snap = override_ctrl.snapshot()
            display_cpu = ovr_snap["requested_worker_duty"] if ovr_snap["active"] else round(cpu_target, 4)

            with status.lock:
                status.phase = phase.name
                status.cycle = cycle_idx
                status.cpu_target = display_cpu
                status.mem_mb = mem_holder.allocated_mb
                status.net_in_kbps = round(net_in, 2)
                status.net_out_kbps = round(net_out, 2)
                status.disk_write_mbps = round(disk_w, 2)
                status.disk_read_mbps = round(disk_r, 2)
                status.updated_at = time.time()

            if phase_key != last_phase_key:
                last_phase_key = phase_key
                print(
                    f"[workload-engine] ts={int(time.time())} cycle={cycle_idx} phase={phase.name} "
                    f"cpu={cpu_target:.2f}c mem={mem_target}MB net={net_in:.0f}/{net_out:.0f}KBps "
                    f"disk={disk_r:.1f}/{disk_w:.1f}MBps",
                    flush=True,
                )

            step_counter += 1
            stop_event.wait(2.0)
    finally:
        # Safe ordered shutdown: stop accepting requests -> stop override -> stop workers
        stop_event.set()
        http_server.shutdown()
        http_server.server_close()
        override_ctrl.shutdown()
        override_ctrl.join(timeout=cfg.shutdown_join_timeout_sec)
        cpu_worker.join(timeout=2.0)
        if start_io_workers:
            disk_worker.join(timeout=2.0)
            net_worker.join(timeout=2.0)


def main() -> None:  # pragma: no cover
    parser = argparse.ArgumentParser(description="Coordinated Kubernetes workload generator")
    parser.add_argument("--mode", choices=["worker", "peer"], default=os.getenv("WORKLOAD_MODE", "worker"))
    parser.add_argument(
        "--schedule",
        choices=list(workload_engine.SCHEDULES.keys()),
        default=os.getenv("WORKLOAD_SCHEDULE", "primary"),
    )
    parser.add_argument("--offset-sec", type=float, default=float(os.getenv("WORKLOAD_OFFSET_SEC", "0")))
    parser.add_argument("--peer-url", default=os.getenv("PEER_URL", "http://traffic-peer:8080"))
    parser.add_argument("--work-dir", default=os.getenv("WORK_DIR", "/var/work"))
    parser.add_argument("--disk-file-mb", type=int, default=int(os.getenv("DISK_FILE_MB", "64")))
    parser.add_argument("--port", type=int, default=int(os.getenv("HTTP_PORT", "8080")))
    args = parser.parse_args()

    if args.mode == "peer":
        workload_engine.run_peer(args)
    else:
        run_coordinated_worker(args)


if __name__ == "__main__":  # pragma: no cover
    main()
