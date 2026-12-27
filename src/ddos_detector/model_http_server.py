"""Standalone HTTP inference server exposing frozen XGBoost Model A in project-system."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
import signal
import threading
from typing import Optional

from src.ddos_detector.model_service import ModelAInferenceService


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
log = logging.getLogger("ddos-model-service")


def make_handler(service: ModelAInferenceService):
    class ModelHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            log.debug(format, *args)

        def _send_json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/healthz", "/health"):
                self._send_json(200, {"status": "ok", "model": service.stats()})
                return
            if path == "/stats":
                self._send_json(200, service.stats())
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path != "/predict":
                self._send_json(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "Invalid Content-Length"})
                return
            raw_body = self.rfile.read(max(0, min(length, 1024 * 1024)))
            try:
                payload = json.loads(raw_body.decode("utf-8"))
                flow_features = payload["features"] if isinstance(payload, dict) and "features" in payload else payload
                result = service.predict(flow_features)
                self._send_json(200, asdict(result))
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})

    return ModelHandler


def serve(host: str = "0.0.0.0", port: int = 8003, service: Optional[ModelAInferenceService] = None) -> None:
    model_svc = service or ModelAInferenceService()
    server = ThreadingHTTPServer((host, port), make_handler(model_svc))

    def _sig(_signum, _frame) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    log.info("Serving frozen Model A inference API on http://%s:%d/predict", host, port)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="XGBoost Model A HTTP Inference Service")
    parser.add_argument("--host", default=os.getenv("MODEL_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.getenv("MODEL_PORT", "8003")))
    args = parser.parse_args()
    serve(host=args.host, port=args.port)
