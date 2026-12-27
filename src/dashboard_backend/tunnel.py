"""Localhost-bound kubectl port-forward tunnel manager for ClusterIP services."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import logging
import os
import socket
import subprocess
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional


log = logging.getLogger("dashboard-tunnels")


@dataclass(frozen=True)
class TunnelSpec:
    """Single ClusterIP service port-forward specification."""

    name: str
    namespace: str
    service: str
    local_port: int
    remote_port: int


# High port defaults (28xxx-29xxx) avoid common Windows Hyper-V excluded port ranges,
# with automatic ephemeral fallback if any preferred port cannot be bound locally.
DEFAULT_TUNNELS: tuple[TunnelSpec, ...] = (
    TunnelSpec("prometheus", "project-system", "svc/prometheus", 29090, 9090),
    TunnelSpec("ddos_gateway_admin", "project-system", "svc/ddos-gateway-admin", 28090, 8090),
    TunnelSpec("ddos_model", "project-system", "svc/ddos-model-service", 28003, 8003),
    TunnelSpec("traffic_generator", "project-system", "svc/traffic-generator", 28002, 8002),
    TunnelSpec("prediction_service", "project-system", "svc/bilstm-prediction-service", 28004, 8004),
    TunnelSpec("autoscaler_service", "project-system", "svc/predictive-autoscaler", 28005, 8005),
    TunnelSpec("opa_service", "project-system", "svc/opa-service", 28181, 8181),
    TunnelSpec("k8s_exporter", "project-system", "svc/k8s-metrics-exporter", 29100, 9100),
)


def _is_port_listening(host: str, port: int, timeout: float = 0.2) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        return sock.connect_ex((host, port)) == 0


def _can_bind_local_port(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def _allocate_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _resolve_local_port(preferred_port: int) -> int:
    if _can_bind_local_port(preferred_port):
        return preferred_port
    fallback = _allocate_free_port()
    log.warning(
        "Preferred local tunnel port %s is unavailable/excluded; using ephemeral port %s",
        preferred_port,
        fallback,
    )
    return fallback


class PortForwardManager:
    """Maintains localhost-only `kubectl port-forward` tunnels during local dev."""

    def __init__(
        self,
        tunnels: tuple[TunnelSpec, ...] = DEFAULT_TUNNELS,
        kubectl_bin: str = "kubectl",
        on_endpoints_changed: Optional[Callable[[Dict[str, int]], None]] = None,
    ) -> None:
        self.tunnels = tunnels
        self.kubectl_bin = kubectl_bin
        self._on_endpoints_changed = on_endpoints_changed
        self._lock = threading.Lock()
        self._procs: Dict[str, subprocess.Popen[str]] = {}
        self._bound_ports: Dict[str, int] = {t.name: t.local_port for t in tunnels}
        self._errors: Dict[str, Deque[str]] = {t.name: deque(maxlen=5) for t in tunnels}
        self._stop_event = threading.Event()
        self._watchdog: Optional[threading.Thread] = None

    def active_ports(self) -> Dict[str, int]:
        with self._lock:
            return dict(self._bound_ports)

    def tunnel_diagnostics(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            out: Dict[str, Dict[str, Any]] = {}
            for spec in self.tunnels:
                port = self._bound_ports.get(spec.name, spec.local_port)
                proc = self._procs.get(spec.name)
                out[spec.name] = {
                    "service": f"{spec.namespace}/{spec.service}",
                    "local_port": port,
                    "remote_port": spec.remote_port,
                    "listening": _is_port_listening("127.0.0.1", port, 0.15),
                    "process_alive": proc is not None and proc.poll() is None,
                    "recent_output": list(self._errors.get(spec.name, ())),
                }
            return out

    def _drain_output(self, spec_name: str, proc: subprocess.Popen[str]) -> None:
        if proc.stdout is None:
            return
        try:
            for line in proc.stdout:
                txt = line.strip()
                if txt:
                    with self._lock:
                        self._errors.setdefault(spec_name, deque(maxlen=5)).append(txt)
        except Exception:
            pass
        finally:
            try:
                proc.stdout.close()
            except Exception:
                pass

    def _spawn(self, spec: TunnelSpec) -> bool:
        current_port = self._bound_ports.get(spec.name, spec.local_port)
        existing = self._procs.get(spec.name)
        if existing is not None and existing.poll() is None and _is_port_listening("127.0.0.1", current_port, 0.15):
            return False

        target_port = _resolve_local_port(spec.local_port)
        port_changed = target_port != current_port
        self._bound_ports[spec.name] = target_port

        cmd: List[str] = [
            self.kubectl_bin,
            "port-forward",
            "-n",
            spec.namespace,
            "--address",
            "127.0.0.1",
            spec.service,
            f"{target_port}:{spec.remote_port}",
        ]
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self._procs[spec.name] = proc
        threading.Thread(
            target=self._drain_output,
            args=(spec.name, proc),
            daemon=True,
            name=f"tunnel-log-{spec.name}",
        ).start()
        return port_changed

    def _notify_ports_if_needed(self) -> None:
        if self._on_endpoints_changed is not None:
            self._on_endpoints_changed(self.active_ports())

    def start(self, wait_ready_sec: float = 6.0) -> None:
        self._stop_event.clear()
        with self._lock:
            for spec in self.tunnels:
                try:
                    self._spawn(spec)
                except OSError as exc:
                    self._errors.setdefault(spec.name, deque(maxlen=5)).append(str(exc))
                    log.warning("Failed starting tunnel %s: %s", spec.name, exc)

        self._notify_ports_if_needed()

        deadline = time.monotonic() + wait_ready_sec
        while time.monotonic() < deadline:
            ports = self.active_ports()
            if all(_is_port_listening("127.0.0.1", ports[s.name], 0.15) for s in self.tunnels):
                break
            time.sleep(0.2)

        if self._watchdog is None or not self._watchdog.is_alive():
            self._watchdog = threading.Thread(
                target=self._watch_loop,
                daemon=True,
                name="dashboard-tunnel-watchdog",
            )
            self._watchdog.start()

    def _watch_loop(self) -> None:
        while not self._stop_event.wait(5.0):
            changed = False
            with self._lock:
                for spec in self.tunnels:
                    proc = self._procs.get(spec.name)
                    port = self._bound_ports.get(spec.name, spec.local_port)
                    alive = proc is not None and proc.poll() is None
                    listening = _is_port_listening("127.0.0.1", port, 0.15)
                    if not alive or not listening:
                        if alive and proc is not None:
                            proc.terminate()
                        self._procs.pop(spec.name, None)
                        try:
                            if self._spawn(spec):
                                changed = True
                        except OSError as exc:
                            self._errors.setdefault(spec.name, deque(maxlen=5)).append(str(exc))
                            log.warning("Failed re-establishing tunnel %s: %s", spec.name, exc)
            if changed:
                self._notify_ports_if_needed()

    def stop(self) -> None:
        self._stop_event.set()
        with self._lock:
            for proc in self._procs.values():
                if proc.poll() is None:
                    proc.terminate()
            for proc in self._procs.values():
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
            self._procs.clear()


def build_local_endpoints_env_overrides(ports: Dict[str, int]) -> Dict[str, str]:
    """Map active tunnel local ports to URL strings."""
    return {
        "prometheus_url": os.getenv("PROMETHEUS_URL", f"http://127.0.0.1:{ports['prometheus']}"),
        "ddos_gateway_admin_url": os.getenv("DDOS_GATEWAY_ADMIN_URL", f"http://127.0.0.1:{ports['ddos_gateway_admin']}"),
        "ddos_model_url": os.getenv("DDOS_MODEL_URL", f"http://127.0.0.1:{ports['ddos_model']}"),
        "traffic_generator_url": os.getenv("TRAFFIC_GENERATOR_URL", f"http://127.0.0.1:{ports['traffic_generator']}"),
        "prediction_service_url": os.getenv("PREDICTION_SERVICE_URL", f"http://127.0.0.1:{ports['prediction_service']}"),
        "autoscaler_service_url": os.getenv("AUTOSCALER_SERVICE_URL", f"http://127.0.0.1:{ports['autoscaler_service']}"),
        "opa_service_url": os.getenv("OPA_SERVICE_URL", f"http://127.0.0.1:{ports['opa_service']}"),
        "k8s_exporter_url": os.getenv("K8S_EXPORTER_URL", f"http://127.0.0.1:{ports['k8s_exporter']}"),
    }
