"""Controlled network traffic generator (benign HTTP and malicious DDoS flood modes)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
import signal
import socket
import threading
import time
from typing import Any, Dict, Optional
import urllib.parse


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
log = logging.getLogger("traffic-generator")


def _utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class TrafficGeneratorRuntime:
    """Drives real benign HTTP flows and controlled malicious DDoS floods to ddos-gateway."""

    def __init__(
        self,
        gateway_url: str = "http://ddos-gateway.project-system.svc.cluster.local:8080",
        flood_target_host: Optional[str] = None,
    ) -> None:
        self.gateway_url = gateway_url.rstrip("/")
        parsed = urllib.parse.urlparse(self.gateway_url)
        self.gateway_host = parsed.hostname or "localhost"
        self.gateway_port = parsed.port or 8080
        self.flood_target_host = flood_target_host or self.gateway_host

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.running = False
        self.mode = "idle"
        self.started_at_iso: Optional[str] = None
        self.stopped_at_iso: Optional[str] = None
        self.requests_sent = 0
        self.requests_accepted = 0
        self.requests_rejected = 0
        self.flood_packets_sent = 0
        self.errors = 0
        self.last_error = ""
        self._benign_conn: Optional[http.client.HTTPConnection] = None

    def start(
        self,
        mode: str = "benign",
        rate_per_sec: float = 4.0,
        duration_sec: float = 0.0,
        flood_pps: int = 1000,
        benign_path: str = "/compute?duration_ms=250&intensity=1.0",
    ) -> Dict[str, Any]:
        if mode not in {"benign", "malicious", "mixed"}:
            raise ValueError(f"Unsupported traffic mode: {mode}")
        clean_path = str(benign_path or "/compute?duration_ms=250&intensity=1.0").strip()
        if not clean_path.startswith("/"):
            clean_path = "/compute?duration_ms=250&intensity=1.0"
        self.stop()

        self._stop_event.clear()
        with self._lock:
            self.running = True
            self.mode = mode
            self.started_at_iso = _utc_iso()
            self.stopped_at_iso = None
            self.last_error = ""

        self._thread = threading.Thread(
            target=self._run_loop,
            args=(mode, float(rate_per_sec), float(duration_sec), int(flood_pps), clean_path),
            daemon=True,
            name=f"traffic-{mode}",
        )
        self._thread.start()
        return self.status()

    def stop(self) -> Dict[str, Any]:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        with self._lock:
            if self.running:
                self.running = False
                self.stopped_at_iso = _utc_iso()
            self.mode = "idle"
        return self.status()

    def _send_http_probe(self, path: str = "/status", keep_alive: bool = False) -> None:
        conn = self._benign_conn if (keep_alive and self._benign_conn is not None) else http.client.HTTPConnection(
            self.gateway_host, self.gateway_port, timeout=2.5
        )
        headers = {
            "User-Agent": "project-traffic-generator/1.0",
            "Connection": "keep-alive" if keep_alive else "close",
        }
        try:
            conn.request("GET", path, headers=headers)
            resp = conn.getresponse()
            resp.read()
            with self._lock:
                self.requests_sent += 1
                if resp.status == 403:
                    self.requests_rejected += 1
                elif 200 <= resp.status < 400:
                    self.requests_accepted += 1
                else:
                    self.errors += 1
            if keep_alive and resp.status < 400 and not resp.will_close:
                self._benign_conn = conn
            else:
                conn.close()
                if keep_alive:
                    self._benign_conn = None
        except Exception as exc:
            conn.close()
            if keep_alive:
                self._benign_conn = None
            with self._lock:
                self.requests_sent += 1
                self.requests_rejected += 1
                self.last_error = str(exc)

    def _send_udp_flood_burst(self, packet_count: int = 150, payload_bytes: int = 516, pps: int = 1000) -> None:
        """Send a real UDP burst (516-byte uniform packets) toward ddos-gateway:8080."""
        payload = b"D" * payload_bytes
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        interval = 1.0 / max(100, pps)
        try:
            target_ip = socket.gethostbyname(self.flood_target_host)
            for _ in range(packet_count):
                if self._stop_event.is_set():
                    break
                sock.sendto(payload, (target_ip, self.gateway_port))
                with self._lock:
                    self.flood_packets_sent += 1
                if interval > 0.0005:
                    time.sleep(interval)
        except Exception as exc:
            with self._lock:
                self.errors += 1
                self.last_error = str(exc)
        finally:
            sock.close()

    def _run_loop(
        self,
        mode: str,
        rate_per_sec: float,
        duration_sec: float,
        flood_pps: int,
        benign_path: str = "/compute?duration_ms=250&intensity=1.0",
    ) -> None:
        deadline = (time.monotonic() + duration_sec) if duration_sec > 0 else None
        period = 1.0 / max(0.5, rate_per_sec)
        try:
            while not self._stop_event.is_set():
                if deadline is not None and time.monotonic() >= deadline:
                    break
                if mode == "benign":
                    self._send_http_probe(benign_path, keep_alive=True)
                    self._stop_event.wait(period)
                elif mode == "malicious":
                    self._send_udp_flood_burst(packet_count=200, payload_bytes=516, pps=flood_pps)
                    # Also probe HTTP path so blocked vs accepted behavior is continuously recorded
                    self._send_http_probe("/status", keep_alive=False)
                    self._stop_event.wait(0.5)
                else:  # mixed
                    self._send_http_probe(benign_path, keep_alive=True)
                    self._send_udp_flood_burst(packet_count=120, payload_bytes=516, pps=flood_pps)
                    self._stop_event.wait(period)
        finally:
            if self._benign_conn is not None:
                try:
                    self._benign_conn.close()
                except Exception:
                    pass
                self._benign_conn = None
            with self._lock:
                self.running = False
                self.mode = "idle"
                self.stopped_at_iso = _utc_iso()

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "running": self.running,
                "mode": self.mode,
                "gateway_url": self.gateway_url,
                "started_at_iso": self.started_at_iso,
                "stopped_at_iso": self.stopped_at_iso,
                "requests_sent": self.requests_sent,
                "requests_accepted": self.requests_accepted,
                "requests_rejected": self.requests_rejected,
                "flood_packets_sent": self.flood_packets_sent,
                "errors": self.errors,
                "last_error": self.last_error,
            }


def make_handler(runtime: TrafficGeneratorRuntime):
    class TrafficHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            log.debug(format, *args)

        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/healthz", "/health"):
                self._send_json(200, {"status": "ok"})
                return
            if path in ("/api/traffic/status", "/status"):
                self._send_json(200, runtime.status())
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            length = int(self.headers.get("Content-Length", "0") or 0)
            body: Dict[str, Any] = {}
            if length > 0:
                raw = self.rfile.read(min(length, 65536))
                try:
                    body = json.loads(raw.decode("utf-8"))
                except json.JSONDecodeError:
                    self._send_json(400, {"error": "Invalid JSON"})
                    return

            if path == "/api/traffic/start":
                try:
                    st = runtime.start(
                        mode=str(body.get("mode", "benign")),
                        rate_per_sec=float(body.get("rate_per_sec", 4.0)),
                        duration_sec=float(body.get("duration_sec", 0.0)),
                        flood_pps=int(body.get("flood_pps", 1000)),
                        benign_path=str(body.get("benign_path", "/compute?duration_ms=250&intensity=1.0")),
                    )
                    self._send_json(200, st)
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                return

            if path == "/api/traffic/stop":
                self._send_json(200, runtime.stop())
                return

            self._send_json(404, {"error": "not found"})

    return TrafficHandler


def serve(host: str = "0.0.0.0", port: int = 8002, gateway_url: Optional[str] = None) -> None:
    rt = TrafficGeneratorRuntime(
        gateway_url=gateway_url
        or os.getenv("GATEWAY_URL", "http://ddos-gateway.project-system.svc.cluster.local:8080"),
        flood_target_host=os.getenv("FLOOD_TARGET_HOST") or None,
    )
    server = ThreadingHTTPServer((host, port), make_handler(rt))

    def _sig(_signum, _frame) -> None:
        rt.stop()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    log.info("Traffic Generator API listening on :%d targeting %s", port, rt.gateway_url)
    try:
        server.serve_forever()
    finally:
        rt.stop()
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Controlled Benign/DDoS Traffic Generator")
    parser.add_argument("--host", default=os.getenv("TRAFFIC_GEN_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.getenv("TRAFFIC_GEN_PORT", "8002")))
    args = parser.parse_args()
    serve(host=args.host, port=args.port)
