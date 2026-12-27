"""Integration tests for DDoS Gateway, persistent connections, mitigation, and remote Model A."""

from __future__ import annotations

import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import sys
import threading
import time
import unittest
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ddos_detector.gateway import (
    GatewayRuntime,
    make_admin_handler,
    make_proxy_handler,
)
from src.ddos_detector.model_http_server import make_handler as make_model_handler
from src.ddos_detector.model_service import ModelAInferenceService
from src.ddos_detector.packet_capture import (
    CapturedPacket,
    PROTO_TCP,
    PROTO_UDP,
    TCP_ACK,
    TCP_FIN,
    TCP_PSH,
    TCP_SYN,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class TestDDoSGatewayAndMitigation(unittest.TestCase):
    def setUp(self) -> None:
        self.upstream_requests: list[str] = []
        upstream_reqs = self.upstream_requests

        class MockWorkload(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args) -> None:
                return

            def do_GET(self) -> None:
                upstream_reqs.append(self.path)
                body = b'{"schedule":"primary","status":"ok"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.upstream_port = _free_port()
        self.upstream_srv = ThreadingHTTPServer(("127.0.0.1", self.upstream_port), MockWorkload)
        threading.Thread(target=self.upstream_srv.serve_forever, daemon=True).start()

        self.model_port = _free_port()
        self.model_srv = ThreadingHTTPServer(
            ("127.0.0.1", self.model_port),
            make_model_handler(ModelAInferenceService()),
        )
        threading.Thread(target=self.model_srv.serve_forever, daemon=True).start()

        self.gw_port = _free_port()
        self.admin_port = _free_port()
        self.runtime = GatewayRuntime(
            target_app_url=f"http://127.0.0.1:{self.upstream_port}",
            listen_port=self.gw_port,
            admin_port=self.admin_port,
            idle_timeout_sec=1.0,
            flow_lifetime_sec=5.0,
            block_ttl_sec=15.0,
            block_source_ip=True,
            enable_iptables=False,
            enable_capture=False,
            model_service_url=f"http://127.0.0.1:{self.model_port}/predict",
        )
        self.proxy_srv = ThreadingHTTPServer(("127.0.0.1", self.gw_port), make_proxy_handler(self.runtime))
        self.admin_srv = ThreadingHTTPServer(("127.0.0.1", self.admin_port), make_admin_handler(self.runtime))
        threading.Thread(target=self.proxy_srv.serve_forever, daemon=True).start()
        threading.Thread(target=self.admin_srv.serve_forever, daemon=True).start()

    def tearDown(self) -> None:
        self.proxy_srv.shutdown()
        self.proxy_srv.server_close()
        self.admin_srv.shutdown()
        self.admin_srv.server_close()
        self.model_srv.shutdown()
        self.model_srv.server_close()
        self.upstream_srv.shutdown()
        self.upstream_srv.server_close()

    def test_benign_forwarding_malicious_blocking_and_persistent_connection(self) -> None:
        # 1. Open persistent HTTP/1.1 connection and send Request #1 (benign)
        conn = http.client.HTTPConnection("127.0.0.1", self.gw_port, timeout=3.0)
        conn.request("GET", "/status", headers={"Connection": "keep-alive"})
        r1 = conn.getresponse()
        r1_body = r1.read()
        self.assertEqual(r1.status, 200)
        self.assertIn(b"primary", r1_body)
        self.assertEqual(len(self.upstream_requests), 1)

        # Feed benign flow packets matching bidirectional HTTP traffic (~100ms session)
        t0 = 1_000_000
        benign_pkts = [
            CapturedPacket(t0, "127.0.0.1", "127.0.0.1", 55000, self.gw_port, PROTO_TCP, 0, TCP_SYN),
            CapturedPacket(t0 + 10_000, "127.0.0.1", "127.0.0.1", self.gw_port, 55000, PROTO_TCP, 0, TCP_SYN | TCP_ACK),
            CapturedPacket(t0 + 20_000, "127.0.0.1", "127.0.0.1", 55000, self.gw_port, PROTO_TCP, 90, TCP_ACK | TCP_PSH),
            CapturedPacket(t0 + 70_000, "127.0.0.1", "127.0.0.1", self.gw_port, 55000, PROTO_TCP, 200, TCP_ACK | TCP_PSH),
            CapturedPacket(t0 + 95_000, "127.0.0.1", "127.0.0.1", 55000, self.gw_port, PROTO_TCP, 0, TCP_FIN | TCP_ACK),
            CapturedPacket(t0 + 100_000, "127.0.0.1", "127.0.0.1", self.gw_port, 55000, PROTO_TCP, 0, TCP_FIN | TCP_ACK),
        ]
        for p in benign_pkts:
            self.runtime.ingest_packet(p)
        benign_events = self.runtime.drain_and_classify_sync(flush_active=True)
        self.assertEqual(len(benign_events), 1)
        self.assertEqual(benign_events[0]["label"], 0)
        self.assertEqual(benign_events[0]["mitigation_action"], "ALLOW_BENIGN")

        # 2. Send Request #2 on the SAME persistent connection while still benign -> succeeds
        conn.request("GET", "/status?step=2", headers={"Connection": "keep-alive"})
        r2 = conn.getresponse()
        r2.read()
        self.assertEqual(r2.status, 200)
        self.assertEqual(len(self.upstream_requests), 2)

        # 3. Simulate a malicious DDoS flood from 127.0.0.1 across 3 UDP flows (meets default threshold=3)
        for burst_idx in range(3):
            sport = 44444 + burst_idx
            for i in range(150):
                self.runtime.ingest_packet(
                    CapturedPacket(
                        t0 + 10_000 + burst_idx * 50_000 + i * 40,
                        "127.0.0.1",
                        "127.0.0.1",
                        sport,
                        self.gw_port,
                        PROTO_UDP,
                        516,
                        0,
                    )
                )
        attack_events = self.runtime.drain_and_classify_sync(flush_active=True)
        self.assertEqual(len(attack_events), 3)
        self.assertEqual(attack_events[0]["label"], 1)
        self.assertEqual(attack_events[0]["mitigation_action"], "BLOCK_FLOW_ONLY")
        self.assertEqual(attack_events[1]["mitigation_action"], "BLOCK_FLOW_ONLY")
        self.assertEqual(attack_events[2]["label"], 1)
        self.assertEqual(attack_events[2]["prediction"], "DDOS ATTACK")
        self.assertEqual(attack_events[2]["mitigation_action"], "BLOCK_FLOW_AND_SOURCE_IP")

        # 4. Subsequent request on the SAME persistent connection (or new connection) must NOT reach upstream!
        try:
            conn.request("GET", "/status?step=3", headers={"Connection": "keep-alive"})
            r3 = conn.getresponse()
            r3.read()
            self.assertEqual(r3.status, 403)
        except (http.client.HTTPException, ConnectionError, OSError):
            # Socket was proactively closed by MitigationManager on Attack classification
            pass
        finally:
            conn.close()

        # New connection from blocked source must receive 403 Forbidden
        conn2 = http.client.HTTPConnection("127.0.0.1", self.gw_port, timeout=3.0)
        conn2.request("GET", "/status?step=4")
        r4 = conn2.getresponse()
        r4_body = json.loads(r4.read().decode("utf-8"))
        conn2.close()
        self.assertEqual(r4.status, 403)
        self.assertTrue(r4_body["blocked"])
        # Confirm upstream did not receive step=3 or step=4
        self.assertEqual(len(self.upstream_requests), 2)

        # 5. Verify observability endpoints & Prometheus metrics reflect real counts
        with urllib.request.urlopen(f"http://127.0.0.1:{self.admin_port}/api/stats") as resp:
            stats = json.loads(resp.read().decode("utf-8"))
        self.assertEqual(stats["model"]["benign_total"], 1)
        self.assertEqual(stats["model"]["attack_total"], 3)
        self.assertEqual(stats["traffic"]["requests_accepted_total"], 2)
        self.assertGreaterEqual(stats["traffic"]["requests_rejected_total"], 1)
        self.assertEqual(stats["mitigation"]["blocked_ips_count"], 1)
        self.assertEqual(stats["mitigation"]["blocked_flows_count"], 3)

        with urllib.request.urlopen(f"http://127.0.0.1:{self.admin_port}/metrics") as resp:
            metrics_text = resp.read().decode("utf-8")
        self.assertIn('ddos_gateway_predictions_total{label="attack"} 3', metrics_text)
        self.assertIn('ddos_gateway_requests_total{decision="accepted"} 2', metrics_text)
        self.assertIn("ddos_gateway_source_ip_blocks_total 1", metrics_text)

        # 6. Unblock restores benign access
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.admin_port}/api/mitigation/unblock",
            data=json.dumps({"src_ip": "127.0.0.1"}).encode("utf-8"),
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            ub = json.loads(resp.read().decode("utf-8"))
        self.assertGreaterEqual(ub["unblocked_entries"], 1)

        conn3 = http.client.HTTPConnection("127.0.0.1", self.gw_port, timeout=3.0)
        conn3.request("GET", "/status?step=5")
        r5 = conn3.getresponse()
        r5.read()
        conn3.close()
        self.assertEqual(r5.status, 200)
        self.assertEqual(len(self.upstream_requests), 3)


if __name__ == "__main__":
    unittest.main()
