"""Controlled Kubernetes workload generator and network traffic peer.

Generates repeatable, bounded resource usage across all 6 monitored dimensions:
  - CPU utilization (Low, Medium, High, Burst, Mixed, Idle/Recovery)
  - Memory utilization (active page-touched buffers below container OOM limits)
  - Network RX/TX (real pod-to-pod HTTP payloads over eth0 via traffic-peer)
  - Disk Read/Write (fsync'd writes and uncached reads via POSIX_FADV_DONTNEED)

Uses Python 3.11 standard library only so images remain lightweight and fast.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
import signal
import sys
import threading
import time
import urllib.parse
import urllib.request


PAGE_SIZE = 4096
MB = 1024 * 1024


@dataclass(frozen=True)
class WorkloadPhase:
    """Target resource profile for a timed workload phase."""

    name: str
    duration_sec: int
    cpu_target_cores: float
    mem_target_mb: int
    net_in_kbps: float
    net_out_kbps: float
    disk_write_mbps: float
    disk_read_mbps: float


# Two heterogeneous, deterministic multi-regime schedules covering:
# Idle, Low CPU, Medium CPU, High CPU, Memory-intensive, Network-intensive,
# Disk-intensive, Mixed workloads, and Recovery periods.
# Phase durations vary (90s-210s) so cycles are non-trivial across 15s sampling.
SCHEDULES: dict[str, list[WorkloadPhase]] = {
    "primary": [
        WorkloadPhase("idle_baseline", 120, 0.03, 24, 5.0, 5.0, 0.0, 0.0),
        WorkloadPhase("low_cpu", 150, 0.18, 48, 40.0, 40.0, 0.2, 0.2),
        WorkloadPhase("medium_cpu", 180, 0.42, 96, 120.0, 120.0, 0.5, 0.5),
        WorkloadPhase("high_cpu", 150, 0.78, 128, 180.0, 180.0, 0.5, 0.5),
        WorkloadPhase("recovery_cool", 120, 0.05, 48, 15.0, 15.0, 0.0, 0.0),
        WorkloadPhase("memory_intensive", 150, 0.22, 320, 60.0, 60.0, 0.5, 0.5),
        WorkloadPhase("network_intensive", 150, 0.30, 96, 900.0, 900.0, 0.2, 0.2),
        WorkloadPhase("disk_rw_intensive", 150, 0.28, 112, 40.0, 40.0, 8.0, 8.0),
        WorkloadPhase("mixed_heavy", 180, 0.68, 280, 650.0, 650.0, 5.0, 5.0),
        WorkloadPhase("idle_recovery_end", 120, 0.04, 32, 10.0, 10.0, 0.0, 0.0),
    ],
    "secondary": [
        WorkloadPhase("low_warmup", 120, 0.14, 64, 50.0, 50.0, 0.2, 0.2),
        WorkloadPhase("mixed_moderate", 180, 0.48, 220, 450.0, 450.0, 4.0, 4.0),
        WorkloadPhase("disk_burst", 150, 0.25, 96, 30.0, 30.0, 10.0, 10.0),
        WorkloadPhase("idle_pause", 120, 0.03, 28, 8.0, 8.0, 0.0, 0.0),
        WorkloadPhase("network_surge", 150, 0.35, 112, 1100.0, 1100.0, 0.3, 0.3),
        WorkloadPhase("high_cpu_compute", 180, 0.82, 160, 140.0, 140.0, 0.5, 0.5),
        WorkloadPhase("memory_spike", 150, 0.20, 340, 80.0, 80.0, 0.4, 0.4),
        WorkloadPhase("recovery_low", 120, 0.08, 48, 20.0, 20.0, 0.0, 0.0),
        WorkloadPhase("medium_ramp", 150, 0.52, 144, 240.0, 240.0, 2.0, 2.0),
        WorkloadPhase("mixed_stress", 150, 0.72, 260, 700.0, 700.0, 6.0, 6.0),
    ],
}


def get_phase_at_offset(schedule: list[WorkloadPhase], elapsed_sec: float) -> tuple[WorkloadPhase, int, float]:
    """Return (active_phase, cycle_index, phase_elapsed_sec) for a cyclic schedule."""
    total_cycle_sec = sum(p.duration_sec for p in schedule)
    if total_cycle_sec <= 0:
        raise ValueError("Schedule duration must be positive.")
    non_neg = max(0.0, float(elapsed_sec))
    cycle_idx = int(non_neg // total_cycle_sec)
    in_cycle = non_neg % total_cycle_sec
    acc = 0.0
    for phase in schedule:
        if in_cycle < acc + phase.duration_sec:
            return phase, cycle_idx, in_cycle - acc
        acc += phase.duration_sec
    return schedule[-1], cycle_idx, float(schedule[-1].duration_sec)


class MemoryHolder:
    """Maintains an active resident buffer touched per page so working_set_bytes responds."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._chunks: list[bytearray] = []
        self._current_mb: int = 0

    def set_target_mb(self, target_mb: int) -> None:
        clamped = max(0, min(int(target_mb), 400))
        with self._lock:
            while len(self._chunks) < clamped:
                buf = bytearray(MB)
                # Touch every 4 KiB page so Linux maps anonymous RSS immediately
                for offset in range(0, MB, PAGE_SIZE):
                    buf[offset] = 0x5A
                self._chunks.append(buf)
            while len(self._chunks) > clamped:
                self._chunks.pop()
            self._current_mb = len(self._chunks)

    def refresh_touch(self, step_byte: int) -> None:
        """Lightly touch active buffers so pages stay in working set rather than cold cache."""
        with self._lock:
            val = step_byte & 0xFF
            for idx, buf in enumerate(self._chunks):
                if idx % 2 == 0:
                    buf[0] = val
                    buf[MB // 2] = val

    @property
    def allocated_mb(self) -> int:
        with self._lock:
            return self._current_mb


class DiskWorker(threading.Thread):
    """Performs bounded fsync'd writes and cache-evicted block reads on emptyDir storage."""

    def __init__(self, work_dir: str, stop_event: threading.Event, file_size_mb: int = 64) -> None:
        super().__init__(daemon=True, name="disk-worker")
        self.work_dir = work_dir
        self.stop_event = stop_event
        self.file_size_bytes = file_size_mb * MB
        self.data_path = os.path.join(work_dir, "io_scratch.bin")
        self._lock = threading.Lock()
        self._write_mbps = 0.0
        self._read_mbps = 0.0
        self._ready = False
        self._rng_block = bytearray((i * 31 + 7) % 251 for i in range(MB))

    def set_targets(self, write_mbps: float, read_mbps: float) -> None:
        with self._lock:
            self._write_mbps = max(0.0, float(write_mbps))
            self._read_mbps = max(0.0, float(read_mbps))

    def _ensure_backing_file(self) -> None:
        os.makedirs(self.work_dir, exist_ok=True)
        if not os.path.exists(self.data_path) or os.path.getsize(self.data_path) < self.file_size_bytes:
            fd = os.open(self.data_path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o644)
            try:
                written = 0
                while written < self.file_size_bytes and not self.stop_event.is_set():
                    os.write(fd, self._rng_block)
                    written += len(self._rng_block)
                os.fsync(fd)
            finally:
                os.close(fd)
        self._ready = True

    def run(self) -> None:
        self._ensure_backing_file()
        w_offset = 0
        r_offset = self.file_size_bytes // 2
        chunk_bytes = MB // 2  # 512 KiB chunks for smooth per-second pacing
        has_fadvise = hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")
        while not self.stop_event.is_set():
            tick_start = time.monotonic()
            with self._lock:
                w_mbps = self._write_mbps
                r_mbps = self._read_mbps

            if w_mbps <= 0.0 and r_mbps <= 0.0:
                self.stop_event.wait(0.5)
                continue

            if w_mbps > 0.0:
                target_w_bytes = int(w_mbps * MB)
                written = 0
                fd = os.open(self.data_path, os.O_WRONLY)
                try:
                    while written < target_w_bytes and not self.stop_event.is_set():
                        n = min(chunk_bytes, target_w_bytes - written)
                        os.pwrite(fd, memoryview(self._rng_block)[:n], w_offset)
                        written += n
                        w_offset = (w_offset + n) % self.file_size_bytes
                    os.fsync(fd)
                    if has_fadvise:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)

            if r_mbps > 0.0 and not self.stop_event.is_set():
                target_r_bytes = int(r_mbps * MB)
                read_done = 0
                fd = os.open(self.data_path, os.O_RDONLY)
                try:
                    if has_fadvise:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    while read_done < target_r_bytes and not self.stop_event.is_set():
                        n = min(chunk_bytes, target_r_bytes - read_done)
                        buf = os.pread(fd, n, r_offset)
                        if not buf:
                            break
                        read_done += len(buf)
                        r_offset = (r_offset + len(buf)) % self.file_size_bytes
                    if has_fadvise:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)

            elapsed = time.monotonic() - tick_start
            if elapsed < 1.0:
                self.stop_event.wait(1.0 - elapsed)


class NetworkWorker(threading.Thread):
    """Drives real HTTP upload/download bytes over eth0 against traffic-peer."""

    def __init__(self, peer_url: str, stop_event: threading.Event) -> None:
        super().__init__(daemon=True, name="net-worker")
        self.peer_url = peer_url.rstrip("/")
        self.stop_event = stop_event
        self._lock = threading.Lock()
        self._in_kbps = 0.0
        self._out_kbps = 0.0
        self._payload_64k = b"X" * (64 * 1024)

    def set_targets(self, in_kbps: float, out_kbps: float) -> None:
        with self._lock:
            self._in_kbps = max(0.0, float(in_kbps))
            self._out_kbps = max(0.0, float(out_kbps))

    def run(self) -> None:
        while not self.stop_event.is_set():
            tick_start = time.monotonic()
            with self._lock:
                in_kbps = self._in_kbps
                out_kbps = self._out_kbps

            if in_kbps <= 0.0 and out_kbps <= 0.0:
                self.stop_event.wait(0.5)
                continue

            try:
                if out_kbps > 0.0:
                    target_out = max(1024, int(out_kbps * 1024))
                    sent = 0
                    while sent < target_out and not self.stop_event.is_set():
                        chunk = self._payload_64k[: min(len(self._payload_64k), target_out - sent)]
                        req = urllib.request.Request(
                            f"{self.peer_url}/upload",
                            data=chunk,
                            method="POST",
                            headers={"Content-Type": "application/octet-stream"},
                        )
                        with urllib.request.urlopen(req, timeout=3.0) as resp:
                            resp.read()
                        sent += len(chunk)

                if in_kbps > 0.0 and not self.stop_event.is_set():
                    target_in = max(1024, int(in_kbps * 1024))
                    req = urllib.request.Request(
                        f"{self.peer_url}/download?bytes={target_in}",
                        method="GET",
                    )
                    with urllib.request.urlopen(req, timeout=4.0) as resp:
                        while resp.read(65536):
                            pass
            except Exception as exc:
                print(f"[net-worker] warning: {exc}", file=sys.stderr, flush=True)
                self.stop_event.wait(0.5)

            elapsed = time.monotonic() - tick_start
            if elapsed < 1.0:
                self.stop_event.wait(1.0 - elapsed)


class CpuWorker(threading.Thread):
    """Generates bounded CPU utilization via duty-cycled floating-point loops."""

    def __init__(self, stop_event: threading.Event, frame_sec: float = 0.05) -> None:
        super().__init__(daemon=True, name="cpu-worker")
        self.stop_event = stop_event
        self.frame_sec = frame_sec
        self._lock = threading.Lock()
        self._target_cores = 0.0

    def set_target_cores(self, target_cores: float) -> None:
        with self._lock:
            self._target_cores = max(0.0, min(float(target_cores), 1.0))

    def run(self) -> None:
        acc = 1.0001
        while not self.stop_event.is_set():
            with self._lock:
                duty = self._target_cores
            if duty <= 0.005:
                self.stop_event.wait(self.frame_sec)
                continue
            busy_sec = self.frame_sec * duty
            sleep_sec = max(0.0, self.frame_sec - busy_sec)
            deadline = time.monotonic() + busy_sec
            while time.monotonic() < deadline:
                # Deterministic CPU work without memory churn
                for _ in range(250):
                    acc = math.sin(acc) * math.cos(acc) + 1.0001
            if sleep_sec > 0.0:
                self.stop_event.wait(sleep_sec)


class StatusState:
    def __init__(self, schedule_name: str) -> None:
        self.schedule_name = schedule_name
        self.lock = threading.Lock()
        self.phase = "initializing"
        self.cycle = 0
        self.mem_mb = 0
        self.cpu_target = 0.0
        self.net_in_kbps = 0.0
        self.net_out_kbps = 0.0
        self.disk_write_mbps = 0.0
        self.disk_read_mbps = 0.0
        self.updated_at = time.time()


def _run_bounded_compute(duration_ms: int, intensity: float) -> tuple[float, int]:
    """Execute bounded duty-cycled floating-point computation for `duration_ms`."""
    t0 = time.monotonic()
    deadline = t0 + (duration_ms / 1000.0)
    frame_sec = 0.02
    acc = 1.0001
    iterations = 0

    while True:
        now = time.monotonic()
        if now >= deadline:
            break
        remaining = deadline - now
        frame = min(frame_sec, remaining)
        busy_sec = frame * intensity
        sleep_sec = max(0.0, frame - busy_sec)
        busy_deadline = now + busy_sec
        while time.monotonic() < busy_deadline:
            for _ in range(250):
                acc = math.sin(acc) * math.cos(acc) + 1.0001
            iterations += 250
        if sleep_sec > 0.0:
            time.sleep(min(sleep_sec, max(0.0, deadline - time.monotonic())))

    elapsed_ms = (time.monotonic() - t0) * 1000.0
    # Reference acc so the loop is never optimized away
    if acc < 0.0:
        iterations += 0
    return round(elapsed_ms, 2), iterations


def start_http_server(port: int, status: StatusState | None = None) -> ThreadingHTTPServer:
    """Start HTTP endpoint for health, phase status, compute, and peer upload/download traffic."""
    payload_chunk = b"P" * (64 * 1024)
    compute_sem = threading.BoundedSemaphore(2)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/healthz":
                body = b'{"status":"ok"}\n'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/status" and status is not None:
                with status.lock:
                    data = {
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
                body = (json.dumps(data) + "\n").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/download":
                qs = urllib.parse.parse_qs(parsed.query)
                try:
                    n_bytes = int(qs.get("bytes", ["65536"])[0])
                except ValueError:
                    n_bytes = 65536
                n_bytes = max(1, min(n_bytes, 16 * MB))
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(n_bytes))
                self.end_headers()
                remaining = n_bytes
                # Perform proportional lightweight hash/CPU work while serving
                acc = 0.5
                while remaining > 0:
                    take = min(len(payload_chunk), remaining)
                    self.wfile.write(payload_chunk[:take])
                    remaining -= take
                    acc = math.sin(acc) + 0.1
                return

            if parsed.path == "/compute":
                qs = urllib.parse.parse_qs(parsed.query)
                try:
                    duration_ms = int(qs.get("duration_ms", ["250"])[0])
                except ValueError:
                    duration_ms = 250
                duration_ms = max(10, min(duration_ms, 1000))

                try:
                    intensity = float(qs.get("intensity", ["1.0"])[0])
                except ValueError:
                    intensity = 1.0
                if not math.isfinite(intensity):
                    intensity = 1.0
                intensity = max(0.1, min(intensity, 1.0))

                if not compute_sem.acquire(blocking=False):
                    body = (
                        json.dumps({"error": "compute_capacity_unavailable", "max_concurrency": 2}) + "\n"
                    ).encode("utf-8")
                    self.send_response(429)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                try:
                    elapsed_ms, iterations = _run_bounded_compute(duration_ms, intensity)
                finally:
                    compute_sem.release()

                body = (
                    json.dumps(
                        {
                            "status": "ok",
                            "duration_ms": duration_ms,
                            "intensity": round(intensity, 4),
                            "elapsed_ms": elapsed_ms,
                            "iterations": iterations,
                        }
                    )
                    + "\n"
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/upload":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    length = 0
                remaining = max(0, min(length, 16 * MB))
                while remaining > 0:
                    chunk = self.rfile.read(min(65536, remaining))
                    if not chunk:
                        break
                    remaining -= len(chunk)
                body = b'{"received":true}\n'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            self.send_response(404)
            self.end_headers()

    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    t = threading.Thread(target=server.serve_forever, daemon=True, name="http-server")
    t.start()
    return server


def run_worker(args: argparse.Namespace) -> None:
    schedule = SCHEDULES[args.schedule]
    stop_event = threading.Event()
    status = StatusState(args.schedule)

    def _handle_sig(_signum, _frame) -> None:
        stop_event.set()

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    mem_holder = MemoryHolder()
    cpu_worker = CpuWorker(stop_event)
    disk_worker = DiskWorker(args.work_dir, stop_event, file_size_mb=args.disk_file_mb)
    net_worker = NetworkWorker(args.peer_url, stop_event)
    http_server = start_http_server(args.port, status=status)

    cpu_worker.start()
    disk_worker.start()
    net_worker.start()

    start_mono = time.monotonic()
    last_phase_key = None
    step_counter = 0

    print(
        f"[workload-engine] Started schedule={args.schedule} offset={args.offset_sec}s "
        f"peer={args.peer_url} work_dir={args.work_dir}",
        flush=True,
    )

    try:
        while not stop_event.is_set():
            elapsed = (time.monotonic() - start_mono) + args.offset_sec
            phase, cycle_idx, phase_elapsed = get_phase_at_offset(schedule, elapsed)
            phase_key = (cycle_idx, phase.name)

            # Smooth sinusoidal modulation (+/- 12%) inside non-idle phases so time series
            # contain realistic intra-phase fluctuations rather than pure flat steps.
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

            cpu_worker.set_target_cores(cpu_target)
            mem_holder.set_target_mb(mem_target)
            mem_holder.refresh_touch(step_counter)
            net_worker.set_targets(net_in, net_out)
            disk_worker.set_targets(disk_w, disk_r)

            with status.lock:
                status.phase = phase.name
                status.cycle = cycle_idx
                status.cpu_target = round(cpu_target, 4)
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
        stop_event.set()
        http_server.shutdown()
        cpu_worker.join(timeout=2.0)
        disk_worker.join(timeout=2.0)
        net_worker.join(timeout=2.0)


def run_peer(args: argparse.Namespace) -> None:
    stop_event = threading.Event()

    def _handle_sig(_signum, _frame) -> None:
        stop_event.set()

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    server = start_http_server(args.port, status=None)
    print(f"[traffic-peer] Listening on 0.0.0.0:{args.port}", flush=True)
    try:
        while not stop_event.is_set():
            stop_event.wait(5.0)
    finally:
        server.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled Kubernetes workload generator")
    parser.add_argument("--mode", choices=["worker", "peer"], default=os.getenv("WORKLOAD_MODE", "worker"))
    parser.add_argument("--schedule", choices=list(SCHEDULES.keys()), default=os.getenv("WORKLOAD_SCHEDULE", "primary"))
    parser.add_argument("--offset-sec", type=float, default=float(os.getenv("WORKLOAD_OFFSET_SEC", "0")))
    parser.add_argument("--peer-url", default=os.getenv("PEER_URL", "http://traffic-peer:8080"))
    parser.add_argument("--work-dir", default=os.getenv("WORK_DIR", "/var/work"))
    parser.add_argument("--disk-file-mb", type=int, default=int(os.getenv("DISK_FILE_MB", "64")))
    parser.add_argument("--port", type=int, default=int(os.getenv("HTTP_PORT", "8080")))
    args = parser.parse_args()

    if args.mode == "peer":
        run_peer(args)
    else:
        run_worker(args)


if __name__ == "__main__":
    main()
