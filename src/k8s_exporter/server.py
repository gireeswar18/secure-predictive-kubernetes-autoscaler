"""HTTP /metrics and /healthz server with 15-second background collection loop."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import signal
import threading
import time
from typing import Optional

from k8s_exporter.collector import (
    ExporterSnapshot,
    MetricsCollectorState,
    format_prometheus_metrics,
)
from k8s_exporter.config import ExporterConfig
from k8s_exporter.k8s_client import K8sApiClient


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
log = logging.getLogger("k8s-exporter")


class ExporterRuntime:
    """Coordinates periodic kubelet/Pod API polling and atomic snapshot reads."""

    def __init__(self, cfg: ExporterConfig, client: Optional[K8sApiClient] = None) -> None:
        self.cfg = cfg
        self.client = client or K8sApiClient(cfg)
        self.state = MetricsCollectorState(cfg)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._snapshot = ExporterSnapshot(
            up=0,
            scrape_errors_total=0,
            scrape_duration_seconds=0.0,
            skipped_containers_total={},
            records=[],
            collected_at_epoch=0.0,
            last_error="Warm-up: initial collection pending",
        )

    def get_snapshot(self) -> ExporterSnapshot:
        with self._lock:
            return self._snapshot

    def run_once(self) -> ExporterSnapshot:
        snap = self.state.collect_once(self.client)
        with self._lock:
            self._snapshot = snap
        return snap

    def _poll_loop(self) -> None:
        log.info(
            "Starting background collection loop (interval=%.1fs, port=%d)",
            self.cfg.poll_interval_sec,
            self.cfg.listen_port,
        )
        while not self._stop_event.is_set():
            snap = self.run_once()
            if snap.up == 1:
                log.debug(
                    "Collected %d container records in %.3fs",
                    len(snap.records),
                    snap.scrape_duration_seconds,
                )
            self._stop_event.wait(self.cfg.poll_interval_sec)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True, name="k8s-exporter-poll")
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)


def make_handler(runtime: ExporterRuntime):
    """Bind an ExporterRuntime to a BaseHTTPRequestHandler subclass."""

    class MetricsHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            snap = runtime.get_snapshot()

            if path == "/metrics":
                body = format_prometheus_metrics(snap).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path in ("/healthz", "/health"):
                payload = json.dumps(
                    {
                        "status": "ok" if snap.up == 1 else "degraded",
                        "up": snap.up,
                        "records": len(snap.records),
                        "scrape_errors_total": snap.scrape_errors_total,
                        "last_error": snap.last_error,
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            self.send_response(404)
            self.end_headers()

        def log_message(self, format: str, *args) -> None:
            # Keep /metrics scrape logs quiet unless debug logging is enabled
            log.debug(format, *args)

    return MetricsHandler


def serve(cfg: Optional[ExporterConfig] = None) -> None:
    """Start background polling and serve /metrics and /healthz until terminated."""
    resolved_cfg = cfg or ExporterConfig()
    runtime = ExporterRuntime(resolved_cfg)
    runtime.start()

    server = ThreadingHTTPServer(
        (resolved_cfg.listen_host, resolved_cfg.listen_port),
        make_handler(runtime),
    )

    def _handle_sig(signum, _frame) -> None:
        log.info("Received signal %s, shutting down exporter...", signum)
        runtime.stop()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    try:
        log.info("Serving Prometheus metrics on http://%s:%d/metrics", resolved_cfg.listen_host, resolved_cfg.listen_port)
        server.serve_forever()
    finally:
        runtime.stop()
        server.server_close()


if __name__ == "__main__":
    serve()
