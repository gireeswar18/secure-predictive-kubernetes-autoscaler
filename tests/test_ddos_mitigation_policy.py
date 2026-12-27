"""Task 2 Tests: Refined Mitigation Policy, Flow Lifetimes, and Scoped Blocking."""

from __future__ import annotations

import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import subprocess
import sys
import threading
import unittest
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import predict_flow
from src.ddos_detector.feature_extractor import CICFlowFeatureExtractor
from src.ddos_detector.flow_monitor import FlowMonitor
from src.ddos_detector.gateway import GatewayRuntime, make_admin_handler, make_proxy_handler
from src.ddos_detector.mitigation import MitigationManager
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


class FakeIptablesRunner:
    """Captures exact iptables CLI invocations without mutating host firewall."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, cmd: list[str] | tuple[str, ...]) -> subprocess.CompletedProcess[str]:
        args = list(cmd)
        self.calls.append(args)
        if "-C" in args:
            return subprocess.CompletedProcess(args, 1, "", "No chain/target/match")
        return subprocess.CompletedProcess(args, 0, "", "")


class TestRefinedMitigationPolicy(unittest.TestCase):
    def test_single_false_positive_does_not_block_source_ip_or_unrelated_ports(self) -> None:
        clock = [1000.0]
        ipt = FakeIptablesRunner()
        mit = MitigationManager(
            flow_block_ttl_sec=30.0,
            source_block_ttl_sec=30.0,
            source_block_threshold=3,
            source_block_window_sec=30.0,
            enable_source_ip_blocking=True,
            enable_iptables=True,
            protected_port=8080,
            time_fn=lambda: clock[0],
            iptables_runner=ipt,
        )

        # Single ATTACK classification (e.g., short 8ms benign Connection: close FP)
        ev1 = mit.record_classification(
            flow_id="10.244.0.14:58486->10.244.0.16:8080/TCP#1",
            src_ip="10.244.0.14",
            src_port=58486,
            dst_ip="10.244.0.16",
            dst_port=8080,
            protocol=PROTO_TCP,
            termination_reason="tcp_fin_both",
            fwd_packets=6,
            bwd_packets=3,
            duration_us=8030,
            features={"Flow Duration": 8030},
            prediction="DDOS ATTACK",
            label=1,
            attack_probability=0.967993,
        )
        self.assertEqual(ev1.label, 1)
        self.assertEqual(ev1.prediction, "DDOS ATTACK")
        self.assertEqual(ev1.flow_mitigation_action, "BLOCK_FLOW")
        self.assertEqual(ev1.source_ip_mitigation_action, "NONE")
        self.assertEqual(ev1.mitigation_action, "BLOCK_FLOW_ONLY")
        self.assertEqual(ev1.window_attack_count, 1)

        # Exact flow is blocked, unrelated port from same IP and other IPs remain allowed
        self.assertIsNotNone(mit.check_request_blocked("10.244.0.14", 58486, PROTO_TCP))
        self.assertEqual(mit.check_request_blocked("10.244.0.14", 58486, PROTO_TCP).scope, "flow")
        self.assertIsNone(mit.check_request_blocked("10.244.0.14", 59000, PROTO_TCP))
        self.assertIsNone(mit.check_request_blocked("10.244.0.19", 40001, PROTO_TCP))
        self.assertEqual(mit.stats()["blocked_ips_count"], 0)
        # Verify iptables added ONLY a port-specific rule, never an IP-wide DROP
        self.assertTrue(any("--sport" in c and "58486" in c for c in ipt.calls))
        self.assertFalse(any("-s" in c and "10.244.0.14" in c and "--sport" not in c for c in ipt.calls))

    def test_sliding_window_deduplication_escalation_expiry_and_unblock(self) -> None:
        clock = [1000.0]
        ipt = FakeIptablesRunner()
        mit = MitigationManager(
            flow_block_ttl_sec=20.0,
            source_block_ttl_sec=30.0,
            source_block_threshold=3,
            source_block_window_sec=15.0,
            enable_source_ip_blocking=True,
            enable_iptables=True,
            protected_port=8080,
            time_fn=lambda: clock[0],
            iptables_runner=ipt,
        )

        # Attack #1 at t=1000
        mit.record_classification(
            flow_id="10.244.0.99:40001->gw:8080/UDP#1",
            src_ip="10.244.0.99", src_port=40001, dst_ip="gw", dst_port=8080,
            protocol=PROTO_UDP, termination_reason="idle_timeout",
            fwd_packets=200, bwd_packets=0, duration_us=200_000, features={},
            prediction="DDOS ATTACK", label=1, attack_probability=0.9999,
        )
        # Duplicate classification of exact same flow_id must NOT count twice
        ev_dup = mit.record_classification(
            flow_id="10.244.0.99:40001->gw:8080/UDP#1",
            src_ip="10.244.0.99", src_port=40001, dst_ip="gw", dst_port=8080,
            protocol=PROTO_UDP, termination_reason="idle_timeout",
            fwd_packets=200, bwd_packets=0, duration_us=200_000, features={},
            prediction="DDOS ATTACK", label=1, attack_probability=0.9999,
        )
        self.assertEqual(ev_dup.window_attack_count, 1)
        self.assertEqual(mit.stats()["duplicate_flow_classifications_total"], 1)
        self.assertEqual(mit.stats()["blocked_ips_count"], 0)

        # Advance 16s (> source_block_window_sec=15s): Attack #1 expires from sliding window!
        clock[0] = 1016.0
        mit.record_classification(
            flow_id="10.244.0.99:40002->gw:8080/UDP#2",
            src_ip="10.244.0.99", src_port=40002, dst_ip="gw", dst_port=8080,
            protocol=PROTO_UDP, termination_reason="idle_timeout",
            fwd_packets=200, bwd_packets=0, duration_us=200_000, features={},
            prediction="DDOS ATTACK", label=1, attack_probability=0.9999,
        )
        self.assertEqual(mit.stats()["blocked_ips_count"], 0)

        # Attack #3 & #4 within window -> crosses threshold=3 -> triggers source_ip block!
        clock[0] = 1018.0
        mit.record_classification(
            flow_id="10.244.0.99:40003->gw:8080/UDP#3",
            src_ip="10.244.0.99", src_port=40003, dst_ip="gw", dst_port=8080,
            protocol=PROTO_UDP, termination_reason="idle_timeout",
            fwd_packets=200, bwd_packets=0, duration_us=200_000, features={},
            prediction="DDOS ATTACK", label=1, attack_probability=0.9999,
        )
        self.assertEqual(mit.stats()["blocked_ips_count"], 0)

        clock[0] = 1020.0
        ev_trig = mit.record_classification(
            flow_id="10.244.0.99:40004->gw:8080/UDP#4",
            src_ip="10.244.0.99", src_port=40004, dst_ip="gw", dst_port=8080,
            protocol=PROTO_UDP, termination_reason="idle_timeout",
            fwd_packets=200, bwd_packets=0, duration_us=200_000, features={},
            prediction="DDOS ATTACK", label=1, attack_probability=0.9999,
        )
        self.assertEqual(ev_trig.source_ip_mitigation_action, "BLOCK_SOURCE_IP")
        self.assertEqual(ev_trig.mitigation_action, "BLOCK_FLOW_AND_SOURCE_IP")
        self.assertEqual(len(ev_trig.triggering_flow_ids), 3)
        self.assertEqual(mit.stats()["blocked_ips_count"], 1)
        self.assertEqual(mit.check_request_blocked("10.244.0.99", 55555, PROTO_TCP).scope, "source_ip")
        # Unrelated benign IP still allowed
        self.assertIsNone(mit.check_request_blocked("10.244.0.25", 55555, PROTO_TCP))

        # Verify TTL expiration cleans up both app block and iptables rules
        clock[0] = 1051.0
        self.assertIsNone(mit.check_request_blocked("10.244.0.99", 55555, PROTO_TCP))
        self.assertEqual(mit.stats()["blocked_ips_count"], 0)
        self.assertTrue(any("-D" in c and "10.244.0.99" in c for c in ipt.calls))

        # Manual unblock test
        clock[0] = 2000.0
        for idx in range(3):
            mit.record_classification(
                flow_id=f"10.244.0.88:{41000+idx}->gw:8080/UDP#{idx+10}",
                src_ip="10.244.0.88", src_port=41000 + idx, dst_ip="gw", dst_port=8080,
                protocol=PROTO_UDP, termination_reason="idle_timeout",
                fwd_packets=200, bwd_packets=0, duration_us=200_000, features={},
                prediction="DDOS ATTACK", label=1, attack_probability=0.9999,
            )
        self.assertEqual(mit.stats()["blocked_ips_count"], 1)
        removed = mit.unblock("10.244.0.88")
        self.assertGreaterEqual(removed, 4)
        self.assertIsNone(mit.check_request_blocked("10.244.0.88", 41000, PROTO_UDP))


class TestFlowLifetimeAndGatewayEndToEnd(unittest.TestCase):
    def test_15s_lifetime_prevents_5s_tail_split_and_3s_unidirectional_catches_continuous_udp(self) -> None:
        ext = CICFlowFeatureExtractor()
        svc = ModelAInferenceService()
        t0 = 1_000_000

        # 6s persistent small-response HTTP session stays intact under 15s lifetime
        mon_http = FlowMonitor(
            idle_timeout_sec=2.0,
            flow_lifetime_sec=15.0,
            unidirectional_flow_lifetime_sec=3.0,
            fin_grace_sec=0.25,
            server_ports={8080},
        )
        pkts_http = [
            CapturedPacket(t0, "10.244.0.18", "10.244.0.17", 40694, 8080, PROTO_TCP, 0, TCP_SYN),
            CapturedPacket(t0 + 300, "10.244.0.17", "10.244.0.18", 8080, 40694, PROTO_TCP, 0, TCP_SYN | TCP_ACK),
            CapturedPacket(t0 + 500, "10.244.0.18", "10.244.0.17", 40694, 8080, PROTO_TCP, 0, TCP_ACK),
        ]
        for k in range(18):
            b = t0 + 1000 + k * 334_000
            pkts_http.extend([
                CapturedPacket(b, "10.244.0.18", "10.244.0.17", 40694, 8080, PROTO_TCP, 117, TCP_ACK | TCP_PSH),
                CapturedPacket(b + 1000, "10.244.0.17", "10.244.0.18", 8080, 40694, PROTO_TCP, 244, TCP_ACK | TCP_PSH),
                CapturedPacket(b + 1200, "10.244.0.18", "10.244.0.17", 40694, 8080, PROTO_TCP, 0, TCP_ACK),
            ])
        for p in pkts_http:
            self.assertEqual(mon_http.ingest_packet(p), [])
        done_http = mon_http.flush_all()
        self.assertEqual(len(done_http), 1)
        self.assertEqual(svc.predict(ext.extract(done_http[0])).label, 0)

        # Continuous single-port UDP flood (1000 pps for 9.5s) finalizes every 3.0s -> 3 windows -> escalates!
        mon_udp = FlowMonitor(
            idle_timeout_sec=2.0,
            flow_lifetime_sec=15.0,
            unidirectional_flow_lifetime_sec=3.0,
            server_ports={8080},
        )
        done_udp = []
        for i in range(9500):
            done_udp.extend(
                mon_udp.ingest_packet(
                    CapturedPacket(t0 + i * 1000, "10.244.0.99", "10.244.0.20", 45000, 8080, PROTO_UDP, 516, 0)
                )
            )
        self.assertEqual(len(done_udp), 3)
        self.assertEqual(done_udp[0].termination_reason, "unidirectional_lifetime")
        for flow in done_udp:
            self.assertEqual(svc.predict(ext.extract(flow)).label, 1)

    def test_persistent_exact_flow_termination_without_collateral_ip_block(self) -> None:
        upstream_reqs: list[str] = []

        class MockApp(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            def log_message(self, format: str, *args) -> None: return
            def do_GET(self) -> None:
                upstream_reqs.append(self.path)
                body = b'{"ok":true}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        up_port = _free_port()
        up_srv = ThreadingHTTPServer(("127.0.0.1", up_port), MockApp)
        threading.Thread(target=up_srv.serve_forever, daemon=True).start()

        gw_port = _free_port()
        admin_port = _free_port()
        rt = GatewayRuntime(
            target_app_url=f"http://127.0.0.1:{up_port}",
            listen_port=gw_port,
            admin_port=admin_port,
            flow_lifetime_sec=15.0,
            unidirectional_flow_lifetime_sec=3.0,
            source_block_threshold=3,
            source_block_window_sec=30.0,
            enable_capture=False,
        )
        p_srv = ThreadingHTTPServer(("127.0.0.1", gw_port), make_proxy_handler(rt))
        a_srv = ThreadingHTTPServer(("127.0.0.1", admin_port), make_admin_handler(rt))
        threading.Thread(target=p_srv.serve_forever, daemon=True).start()
        threading.Thread(target=a_srv.serve_forever, daemon=True).start()

        try:
            # Open persistent connection P1
            c1 = http.client.HTTPConnection("127.0.0.1", gw_port, timeout=3.0)
            c1.request("GET", "/status", headers={"Connection": "keep-alive"})
            r1 = c1.getresponse()
            r1.read()
            self.assertEqual(r1.status, 200)
            c1_port = c1.sock.getsockname()[1]

            # Classify P1's exact TCP flow as ATTACK (single attack event -> flow block only)
            t0 = 2_000_000
            for i in range(50):
                rt.ingest_packet(
                    CapturedPacket(t0 + i * 20, "127.0.0.1", "127.0.0.1", c1_port, gw_port, PROTO_TCP, 516, TCP_ACK)
                )
            evs = rt.drain_and_classify_sync(flush_active=True)
            self.assertEqual(len(evs), 1)
            self.assertEqual(evs[0]["mitigation_action"], "BLOCK_FLOW_ONLY")

            # Subsequent request on blocked persistent connection c1 must fail/403
            try:
                c1.request("GET", "/status?after=1", headers={"Connection": "keep-alive"})
                r_blocked = c1.getresponse()
                r_blocked.read()
                self.assertEqual(r_blocked.status, 403)
            except (http.client.HTTPException, OSError):
                pass
            finally:
                c1.close()

            # Unrelated connection c2 from SAME IP 127.0.0.1 MUST STILL SUCCEED!
            c2 = http.client.HTTPConnection("127.0.0.1", gw_port, timeout=3.0)
            c2.request("GET", "/status?unrelated=1")
            r2 = c2.getresponse()
            r2.read()
            c2.close()
            self.assertEqual(r2.status, 200)
            self.assertEqual(len(upstream_reqs), 2)

            # Verify Model A standalone parity
            clf, feats = predict_flow.load_model_and_features()
            sample = dict(predict_flow.DEFAULT_ATTACK_EXAMPLE)
            self.assertEqual(rt.predictor.predict(sample).label, predict_flow.classify_flow(sample, clf, feats)["label"])
        finally:
            p_srv.shutdown()
            p_srv.server_close()
            a_srv.shutdown()
            a_srv.server_close()
            up_srv.shutdown()
            up_srv.server_close()


if __name__ == "__main__":
    unittest.main()
