"""Network-flow-monitored DDoS Gateway and Prometheus/Dashboard observability server.

Architecture:
  Client / Traffic Generator
    -> Gateway Ingress Proxy (:8080, HTTP/1.1 with keep-alive support)
       - AF_PACKET captures eth0 L2/L3/L4 packets on port 8080
       - FlowMonitor aggregates packets by 5-tuple & finalizes on FIN/RST/idle/lifetime
       - CICFlowFeatureExtractor computes exact 14 CIC-DDoS2019 features
       - ModelA (local or HTTP ddos-model-service) classifies Benign (0) vs Attack (1)
       - MitigationManager blocks malicious flows/sources (including persistent sockets)
       - Benign requests are forwarded to TARGET_APP_URL (workload-primary:8080)
    -> Management & Metrics API (:8090): /healthz, /metrics, /api/stats, /api/events, /api/flows/*
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import math
import os
import queue
import signal
import socket
import threading
import time
from typing import Any, Dict, List, Optional, Set
import urllib.parse
import urllib.request

from src.ddos_detector.feature_extractor import CICFlowFeatureExtractor, FeatureExtractionError
from src.ddos_detector.flow_monitor import CompletedFlow, FlowMonitor
from src.ddos_detector.mitigation import MitigationManager
from src.ddos_detector.model_service import FlowPredictionResult, ModelAInferenceService
from src.ddos_detector.packet_capture import AfPacketCapturer, CapturedPacket, PROTO_TCP


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
log = logging.getLogger("ddos-gateway")


def _sanitize_json(obj: Any) -> Any:
    """Convert NaN/Inf floats to None for strict RFC-8259 browser JSON responses."""
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _discover_local_ips() -> Set[str]:
    ips: Set[str] = set()
    pod_ip = os.getenv("POD_IP", "").strip()
    if pod_ip and not pod_ip.startswith("127."):
        ips.add(pod_ip)
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith("127."):
                ips.add(ip)
    except OSError:
        pass
    return ips


class RemoteModelClient:
    """HTTP client calling standalone ddos-model-service (/predict) in project-system."""

    def __init__(self, predict_url: str, timeout_sec: float = 3.0) -> None:
        self.predict_url = predict_url.rstrip("/")
        if not self.predict_url.endswith("/predict"):
            self.predict_url = f"{self.predict_url}/predict"
        self.timeout_sec = float(timeout_sec)
        self._lock = threading.Lock()
        self.inferences_total = 0
        self.benign_total = 0
        self.attack_total = 0
        self.errors_total = 0

    def predict(self, flow_record: Dict[str, Any]) -> FlowPredictionResult:
        # Python json.dumps preserves NaN; remote Python model_http_server parses NaN natively.
        body = json.dumps({"features": flow_record}).encode("utf-8")
        req = urllib.request.Request(
            self.predict_url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            res = FlowPredictionResult(
                prediction=str(data["prediction"]),
                label=int(data["label"]),
                attack_probability=float(data["attack_probability"]),
                benign_probability=float(data["benign_probability"]),
                confidence_pct=float(data["confidence_pct"]),
                inference_latency_ms=float(data.get("inference_latency_ms", 0.0)),
                threshold=float(data.get("threshold", 0.50)),
            )
            with self._lock:
                self.inferences_total += 1
                if res.label == 1:
                    self.attack_total += 1
                else:
                    self.benign_total += 1
            return res
        except Exception:
            with self._lock:
                self.errors_total += 1
            raise

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "model_service_url": self.predict_url,
                "threshold": 0.50,
                "inferences_total": self.inferences_total,
                "benign_total": self.benign_total,
                "attack_total": self.attack_total,
                "errors_total": self.errors_total,
            }


class GatewayRuntime:
    """Coordinates packet capture, flow aggregation, Model A inference, mitigation, and proxy metrics."""

    def __init__(
        self,
        *,
        target_app_url: str = "http://workload-primary.lstm-experiments.svc.cluster.local:8080",
        listen_port: int = 8080,
        admin_port: int = 8090,
        interface: str = "eth0",
        idle_timeout_sec: float = 2.0,
        flow_lifetime_sec: float = 15.0,
        unidirectional_flow_lifetime_sec: float = 3.0,
        flow_block_ttl_sec: float = 30.0,
        source_block_ttl_sec: float = 30.0,
        source_block_threshold: int = 3,
        source_block_window_sec: float = 30.0,
        enable_source_ip_blocking: bool = True,
        enable_iptables: bool = False,
        enable_capture: bool = True,
        model_service_url: Optional[str] = None,
        local_ips: Optional[Set[str]] = None,
        predictor: Optional[Any] = None,
        block_ttl_sec: Optional[float] = None,
        block_source_ip: Optional[bool] = None,
    ) -> None:
        self.target_app_url = target_app_url.rstrip("/")
        parsed_target = urllib.parse.urlparse(self.target_app_url)
        self.target_host = parsed_target.hostname or "localhost"
        self.target_port = parsed_target.port or (443 if parsed_target.scheme == "https" else 80)

        self.listen_port = int(listen_port)
        self.admin_port = int(admin_port)
        self.enable_capture = bool(enable_capture)

        self.flow_monitor = FlowMonitor(
            idle_timeout_sec=idle_timeout_sec,
            flow_lifetime_sec=flow_lifetime_sec,
            unidirectional_flow_lifetime_sec=unidirectional_flow_lifetime_sec,
            server_ports={self.listen_port},
        )
        self.feature_extractor = CICFlowFeatureExtractor()

        if predictor is not None:
            self.predictor = predictor
        elif model_service_url:
            self.predictor = RemoteModelClient(model_service_url)
        else:
            self.predictor = ModelAInferenceService()

        self.mitigation = MitigationManager(
            flow_block_ttl_sec=flow_block_ttl_sec,
            source_block_ttl_sec=source_block_ttl_sec,
            source_block_threshold=source_block_threshold,
            source_block_window_sec=source_block_window_sec,
            enable_source_ip_blocking=enable_source_ip_blocking,
            enable_iptables=enable_iptables,
            protected_port=self.listen_port,
            block_ttl_sec=block_ttl_sec,
            block_source_ip=block_source_ip,
        )

        self._flow_queue: queue.Queue[CompletedFlow] = queue.Queue(maxsize=10_000)
        self._stop_event = threading.Event()
        self._expiry_thread: Optional[threading.Thread] = None
        self._classifier_thread: Optional[threading.Thread] = None

        resolved_ips = local_ips if local_ips is not None else _discover_local_ips()
        self.capturer: Optional[AfPacketCapturer] = None
        if self.enable_capture:
            self.capturer = AfPacketCapturer(
                interface=interface,
                monitored_ports={self.listen_port},
                local_ips=resolved_ips,
                on_packet=self.ingest_packet,
                on_error=self._record_capture_error,
            )

        self._stats_lock = threading.Lock()
        self.requests_accepted_total = 0
        self.requests_rejected_total = 0
        self.upstream_errors_total = 0
        self.extraction_errors_total = 0
        self.inference_errors_total = 0
        self.capture_errors_total = 0
        self.last_attack_probability: Optional[float] = None
        self.last_error: str = ""

    def _record_capture_error(self, msg: str) -> None:
        with self._stats_lock:
            self.capture_errors_total += 1
            self.last_error = msg
        log.warning(msg)

    def ingest_packet(self, pkt: CapturedPacket) -> None:
        """Ingest one captured packet into FlowMonitor and queue any finalized flows."""
        done_flows = self.flow_monitor.ingest_packet(pkt)
        for flow in done_flows:
            self._enqueue_completed_flow(flow)

    def _enqueue_completed_flow(self, flow: CompletedFlow) -> None:
        try:
            self._flow_queue.put_nowait(flow)
        except queue.Full:
            log.warning("Completed flow queue full; dropping flow %s", flow.flow_id)

    def process_completed_flow(self, flow: CompletedFlow) -> Optional[dict]:
        """Extract 14 features, run Model A inference, and record mitigation decision."""
        try:
            features = self.feature_extractor.extract(flow)
        except (FeatureExtractionError, Exception) as exc:
            with self._stats_lock:
                self.extraction_errors_total += 1
                self.last_error = f"Feature extraction failed for {flow.flow_id}: {exc}"
            log.warning("Feature extraction error on %s: %s", flow.flow_id, exc)
            return None

        try:
            pred = self.predictor.predict(features)
        except Exception as exc:
            with self._stats_lock:
                self.inference_errors_total += 1
                self.last_error = f"Model A inference failed for {flow.flow_id}: {exc}"
            log.warning("Model A inference error on %s: %s", flow.flow_id, exc)
            return None

        with self._stats_lock:
            self.last_attack_probability = pred.attack_probability

        event = self.mitigation.record_classification(
            flow_id=flow.flow_id,
            src_ip=flow.flow_key.src_ip,
            src_port=flow.flow_key.src_port,
            dst_ip=flow.flow_key.dst_ip,
            dst_port=flow.flow_key.dst_port,
            protocol=flow.flow_key.protocol,
            termination_reason=flow.termination_reason,
            fwd_packets=flow.fwd_packets,
            bwd_packets=flow.bwd_packets,
            duration_us=flow.duration_us,
            features=_sanitize_json(features),
            prediction=pred.prediction,
            label=pred.label,
            attack_probability=pred.attack_probability,
        )
        if pred.label == 1:
            log.warning(
                "DDOS DETECTED flow=%s prob=%.4f action=%s",
                flow.flow_id,
                pred.attack_probability,
                event.mitigation_action,
            )
        return asdict(event)

    def drain_and_classify_sync(self, flush_active: bool = False) -> List[dict]:
        """Synchronously process all queued (and optionally active) flows; used by tests."""
        if flush_active:
            for flow in self.flow_monitor.flush_all():
                self._enqueue_completed_flow(flow)
        results: List[dict] = []
        while True:
            try:
                flow = self._flow_queue.get_nowait()
            except queue.Empty:
                break
            res = self.process_completed_flow(flow)
            if res is not None:
                results.append(res)
            self._flow_queue.task_done()
        return results

    def _expiry_loop(self) -> None:
        while not self._stop_event.is_set():
            now_us = time.time_ns() // 1_000
            for flow in self.flow_monitor.expire_flows(now_us):
                self._enqueue_completed_flow(flow)
            self.mitigation.purge_expired()
            self._stop_event.wait(0.25)

    def _classifier_loop(self) -> None:
        while not self._stop_event.is_set() or not self._flow_queue.empty():
            try:
                flow = self._flow_queue.get(timeout=0.25)
            except queue.Empty:
                continue
            try:
                self.process_completed_flow(flow)
            finally:
                self._flow_queue.task_done()

    def start_background(self) -> None:
        self._stop_event.clear()
        self._expiry_thread = threading.Thread(target=self._expiry_loop, daemon=True, name="flow-expiry")
        self._classifier_thread = threading.Thread(target=self._classifier_loop, daemon=True, name="flow-classifier")
        self._expiry_thread.start()
        self._classifier_thread.start()
        if self.capturer is not None:
            self.capturer.start()

    def stop_background(self) -> None:
        self._stop_event.set()
        if self.capturer is not None:
            self.capturer.stop()
        if self._expiry_thread is not None:
            self._expiry_thread.join(timeout=2.0)
        if self._classifier_thread is not None:
            self._classifier_thread.join(timeout=2.0)

    def record_request_decision(self, accepted: bool, upstream_error: bool = False) -> None:
        with self._stats_lock:
            if accepted:
                self.requests_accepted_total += 1
            else:
                self.requests_rejected_total += 1
            if upstream_error:
                self.upstream_errors_total += 1

    def stats_snapshot(self) -> Dict[str, Any]:
        cap_stats = self.capturer.stats() if self.capturer is not None else {"running": False, "packets_captured_total": 0, "malformed_packets_total": 0}
        flow_stats = self.flow_monitor.stats()
        model_stats = self.predictor.stats()
        mit_stats = self.mitigation.stats()
        with self._stats_lock:
            req_acc = self.requests_accepted_total
            req_rej = self.requests_rejected_total
            up_err = self.upstream_errors_total
            ext_err = self.extraction_errors_total
            inf_err = self.inference_errors_total
            cap_err = self.capture_errors_total
            last_prob = self.last_attack_probability
            last_err = self.last_error

        return _sanitize_json(
            {
                "status": "ok",
                "target_app_url": self.target_app_url,
                "listen_port": self.listen_port,
                "admin_port": self.admin_port,
                "capture": cap_stats,
                "flows": flow_stats,
                "model": model_stats,
                "mitigation": mit_stats,
                "traffic": {
                    "requests_accepted_total": req_acc,
                    "requests_rejected_total": req_rej,
                    "upstream_errors_total": up_err,
                },
                "errors": {
                    "capture_errors_total": cap_err,
                    "malformed_packets_total": cap_stats.get("malformed_packets_total", 0),
                    "extraction_errors_total": ext_err,
                    "inference_errors_total": inf_err,
                    "last_error": last_err,
                },
                "last_attack_probability": last_prob,
            }
        )

    def prometheus_metrics(self) -> str:
        s = self.stats_snapshot()
        cap = s["capture"]
        flows = s["flows"]
        model = s["model"]
        mit = s["mitigation"]
        traffic = s["traffic"]
        errs = s["errors"]
        lines = [
            "# HELP ddos_gateway_up 1 when the DDoS gateway is running",
            "# TYPE ddos_gateway_up gauge",
            "ddos_gateway_up 1",
            "# HELP ddos_gateway_packets_captured_total Total packets captured at gateway ingress",
            "# TYPE ddos_gateway_packets_captured_total counter",
            f"ddos_gateway_packets_captured_total {int(cap.get('packets_captured_total', 0))}",
            "# HELP ddos_gateway_packets_malformed_total Total malformed packets dropped",
            "# TYPE ddos_gateway_packets_malformed_total counter",
            f"ddos_gateway_packets_malformed_total {int(errs['malformed_packets_total'])}",
            "# HELP ddos_gateway_flows_active Currently active 5-tuple flows",
            "# TYPE ddos_gateway_flows_active gauge",
            f"ddos_gateway_flows_active {int(flows['active_flows'])}",
            "# HELP ddos_gateway_flows_completed_total Total completed flows evaluated",
            "# TYPE ddos_gateway_flows_completed_total counter",
            f"ddos_gateway_flows_completed_total {int(flows['flows_completed_total'])}",
            "# HELP ddos_gateway_predictions_total Flow classifications by Model A label",
            "# TYPE ddos_gateway_predictions_total counter",
            f'ddos_gateway_predictions_total{{label="benign"}} {int(model["benign_total"])}',
            f'ddos_gateway_predictions_total{{label="attack"}} {int(model["attack_total"])}',
            "# HELP ddos_gateway_requests_total HTTP requests handled by gateway decision",
            "# TYPE ddos_gateway_requests_total counter",
            f'ddos_gateway_requests_total{{decision="accepted"}} {int(traffic["requests_accepted_total"])}',
            f'ddos_gateway_requests_total{{decision="rejected"}} {int(traffic["requests_rejected_total"])}',
            "# HELP ddos_gateway_blocked_sources Currently active blocked source IPs",
            "# TYPE ddos_gateway_blocked_sources gauge",
            f"ddos_gateway_blocked_sources {int(mit['blocked_ips_count'])}",
            "# HELP ddos_gateway_blocked_flows Currently active blocked 5-tuple flows",
            "# TYPE ddos_gateway_blocked_flows gauge",
            f"ddos_gateway_blocked_flows {int(mit['blocked_flows_count'])}",
            "# HELP ddos_gateway_flow_blocks_total Cumulative flow-level blocks triggered",
            "# TYPE ddos_gateway_flow_blocks_total counter",
            f"ddos_gateway_flow_blocks_total {int(mit['flow_blocks_total'])}",
            "# HELP ddos_gateway_source_ip_blocks_total Cumulative source-IP blocks triggered",
            "# TYPE ddos_gateway_source_ip_blocks_total counter",
            f"ddos_gateway_source_ip_blocks_total {int(mit['source_ip_blocks_total'])}",
            "# HELP ddos_gateway_extraction_errors_total Feature extraction errors",
            "# TYPE ddos_gateway_extraction_errors_total counter",
            f"ddos_gateway_extraction_errors_total {int(errs['extraction_errors_total'])}",
            "# HELP ddos_gateway_inference_errors_total Model A inference errors",
            "# TYPE ddos_gateway_inference_errors_total counter",
            f"ddos_gateway_inference_errors_total {int(errs['inference_errors_total'])}",
        ]
        if s["last_attack_probability"] is not None:
            lines.extend(
                [
                    "# HELP ddos_gateway_last_attack_probability Most recent Model A attack probability",
                    "# TYPE ddos_gateway_last_attack_probability gauge",
                    f"ddos_gateway_last_attack_probability {float(s['last_attack_probability']):.6f}",
                ]
            )
        return "\n".join(lines) + "\n"


def make_proxy_handler(runtime: GatewayRuntime):
    """HTTP/1.1 reverse-proxy handler enforcing flow/source blocks on every request."""

    class ProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:
            log.debug(format, *args)

        def setup(self) -> None:
            super().setup()
            c_ip, c_port = self.client_address[0], int(self.client_address[1])
            runtime.mitigation.register_connection(c_ip, c_port, self.connection)

        def finish(self) -> None:
            c_ip, c_port = self.client_address[0], int(self.client_address[1])
            runtime.mitigation.unregister_connection(c_ip, c_port, self.connection)
            super().finish()

        def _forward_request(self, method: str) -> None:
            c_ip, c_port = self.client_address[0], int(self.client_address[1])
            block = runtime.mitigation.check_request_blocked(c_ip, c_port, PROTO_TCP)
            if block is not None:
                runtime.record_request_decision(accepted=False)
                payload = json.dumps(
                    {
                        "blocked": True,
                        "reason": block.reason,
                        "flow_id": block.flow_id,
                        "scope": block.scope,
                    }
                ).encode("utf-8")
                self.close_connection = True
                try:
                    self.send_response(403)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(payload)
                except OSError:
                    pass
                return

            content_len = 0
            if "Content-Length" in self.headers:
                try:
                    content_len = max(0, int(self.headers["Content-Length"]))
                except ValueError:
                    content_len = 0
            body = self.rfile.read(content_len) if content_len > 0 else None

            fwd_headers = {
                k: v
                for k, v in self.headers.items()
                if k.lower() not in {"host", "connection", "keep-alive", "proxy-connection", "transfer-encoding"}
            }
            fwd_headers["Connection"] = "close"

            conn = http.client.HTTPConnection(runtime.target_host, runtime.target_port, timeout=5.0)
            try:
                conn.request(method, self.path, body=body, headers=fwd_headers)
                resp = conn.getresponse()
                resp_body = resp.read()
                resp_status = resp.status
                resp_headers = resp.getheaders()
            except Exception as exc:
                runtime.record_request_decision(accepted=False, upstream_error=True)
                err_body = json.dumps({"error": f"Upstream application error: {exc}"}).encode("utf-8")
                self.close_connection = True
                try:
                    self.send_response(502)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err_body)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(err_body)
                except OSError:
                    pass
                return
            finally:
                conn.close()

            runtime.record_request_decision(accepted=True)
            try:
                self.send_response(resp_status)
                for h_key, h_val in resp_headers:
                    if h_key.lower() in {"transfer-encoding", "connection", "content-length"}:
                        continue
                    self.send_header(h_key, h_val)
                self.send_header("Content-Length", str(len(resp_body)))
                # Keep persistent client socket open unless connection requested close
                if self.headers.get("Connection", "").lower() == "close":
                    self.close_connection = True
                    self.send_header("Connection", "close")
                self.end_headers()
                if method != "HEAD":
                    self.wfile.write(resp_body)
            except OSError:
                self.close_connection = True

        def do_GET(self) -> None:
            self._forward_request("GET")

        def do_POST(self) -> None:
            self._forward_request("POST")

        def do_HEAD(self) -> None:
            self._forward_request("HEAD")

        def do_PUT(self) -> None:
            self._forward_request("PUT")

        def do_DELETE(self) -> None:
            self._forward_request("DELETE")

    return ProxyHandler


def make_admin_handler(runtime: GatewayRuntime):
    """Management and Prometheus observability handler on separate port (:8090)."""

    class AdminHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            log.debug(format, *args)

        def _send_json(self, code: int, payload: Any) -> None:
            body = json.dumps(_sanitize_json(payload)).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if path in ("/healthz", "/health"):
                snap = runtime.stats_snapshot()
                self._send_json(200, {"status": "ok", "capture_running": snap["capture"]["running"]})
                return
            if path == "/metrics":
                body = runtime.prometheus_metrics().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/api/stats":
                self._send_json(200, runtime.stats_snapshot())
                return
            if path == "/api/events":
                try:
                    limit = int(qs.get("limit", ["100"])[0])
                except ValueError:
                    limit = 100
                self._send_json(200, {"events": runtime.mitigation.recent_events(limit=max(1, min(limit, 500)))})
                return
            if path == "/api/flows/active":
                self._send_json(200, {"active_flows": runtime.flow_monitor.active_flows_snapshot()})
                return
            if path == "/api/flows/blocked":
                self._send_json(200, runtime.mitigation.active_blocks())
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path != "/api/mitigation/unblock":
                self._send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0") or 0)
            src_ip = None
            if length > 0:
                raw = self.rfile.read(min(length, 65536))
                try:
                    data = json.loads(raw.decode("utf-8"))
                    src_ip = data.get("src_ip")
                except json.JSONDecodeError:
                    pass
            removed = runtime.mitigation.unblock(src_ip=src_ip)
            self._send_json(200, {"unblocked_entries": removed, "src_ip": src_ip})

    return AdminHandler


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def serve(runtime: Optional[GatewayRuntime] = None) -> None:
    default_ttl = os.getenv("BLOCK_TTL_SEC", "30.0")
    rt = runtime or GatewayRuntime(
        target_app_url=os.getenv(
            "TARGET_APP_URL",
            "http://workload-primary.lstm-experiments.svc.cluster.local:8080",
        ),
        listen_port=int(os.getenv("GATEWAY_PORT", "8080")),
        admin_port=int(os.getenv("ADMIN_PORT", "8090")),
        interface=os.getenv("CAPTURE_INTERFACE", "eth0"),
        idle_timeout_sec=float(os.getenv("FLOW_IDLE_TIMEOUT_SEC", "2.0")),
        flow_lifetime_sec=float(os.getenv("FLOW_LIFETIME_SEC", "15.0")),
        unidirectional_flow_lifetime_sec=float(os.getenv("UNIDIRECTIONAL_FLOW_LIFETIME_SEC", "3.0")),
        flow_block_ttl_sec=float(os.getenv("FLOW_BLOCK_TTL_SEC", default_ttl)),
        source_block_ttl_sec=float(os.getenv("SOURCE_BLOCK_TTL_SEC", default_ttl)),
        source_block_threshold=int(os.getenv("SOURCE_BLOCK_THRESHOLD", "3")),
        source_block_window_sec=float(os.getenv("SOURCE_BLOCK_WINDOW_SEC", "30.0")),
        enable_source_ip_blocking=_env_bool(
            "ENABLE_SOURCE_IP_BLOCKING", _env_bool("BLOCK_SOURCE_IP", True)
        ),
        enable_iptables=_env_bool("ENABLE_IPTABLES_MITIGATION", False),
        enable_capture=_env_bool("ENABLE_PACKET_CAPTURE", True),
        model_service_url=os.getenv("MODEL_SERVICE_URL") or None,
    )

    rt.start_background()
    proxy_server = ThreadingHTTPServer(("0.0.0.0", rt.listen_port), make_proxy_handler(rt))
    admin_server = ThreadingHTTPServer(("0.0.0.0", rt.admin_port), make_admin_handler(rt))

    def _sig(_signum, _frame) -> None:
        threading.Thread(target=proxy_server.shutdown, daemon=True).start()
        threading.Thread(target=admin_server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    admin_thread = threading.Thread(target=admin_server.serve_forever, daemon=True, name="admin-http")
    admin_thread.start()
    log.info(
        "DDoS Gateway listening on :%d (admin/metrics :%d) -> %s",
        rt.listen_port,
        rt.admin_port,
        rt.target_app_url,
    )
    try:
        proxy_server.serve_forever()
    finally:
        rt.stop_background()
        proxy_server.server_close()
        admin_server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Network-Flow-Based DDoS Gateway")
    parser.add_argument("--no-capture", action="store_true", help="Disable AF_PACKET capture (test mode)")
    args = parser.parse_args()
    if args.no_capture:
        os.environ["ENABLE_PACKET_CAPTURE"] = "false"
    serve()
