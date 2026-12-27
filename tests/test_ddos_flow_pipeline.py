"""Validation tests for Packet Capture, Five-Tuple FlowMonitor, CIC-DDoS2019 Feature Extraction, and Model A."""

from __future__ import annotations

import json
import math
from pathlib import Path
import socket
import struct
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import predict_flow
from src.ddos_detector.feature_extractor import (
    CICFlowFeatureExtractor,
    FeatureExtractionError,
    MODEL_A_FEATURES,
)
from src.ddos_detector.flow_monitor import FlowMonitor
from src.ddos_detector.model_service import ModelAInferenceService
from src.ddos_detector.packet_capture import (
    CapturedPacket,
    ETH_P_IP,
    PROTO_TCP,
    PROTO_UDP,
    PacketParseError,
    TCP_ACK,
    TCP_FIN,
    TCP_PSH,
    TCP_RST,
    TCP_SYN,
    TCP_URG,
    parse_ethernet_ipv4_packet,
    parse_ipv4_packet,
)


def _build_eth_ipv4_tcp(
    src_ip: str,
    dst_ip: str,
    src_port: int,
    dst_port: int,
    flags: int,
    payload: bytes = b"",
) -> bytes:
    eth = b"\xaa\xbb\xcc\xdd\xee\xff\x11\x22\x33\x44\x55\x66" + struct.pack("!H", ETH_P_IP)
    tcp_len = 20 + len(payload)
    ip_total = 20 + tcp_len
    ip_hdr = struct.pack(
        "!BBHHHBBH4s4s",
        0x45,
        0,
        ip_total,
        1,
        0,
        64,
        PROTO_TCP,
        0,
        socket.inet_aton(src_ip),
        socket.inet_aton(dst_ip),
    )
    tcp_hdr = struct.pack(
        "!HHIIBBHHH",
        src_port,
        dst_port,
        1000,
        1,
        5 << 4,
        flags,
        65535,
        0,
        0,
    )
    return eth + ip_hdr + tcp_hdr + payload


def _build_eth_ipv4_udp(
    src_ip: str,
    dst_ip: str,
    src_port: int,
    dst_port: int,
    payload: bytes,
) -> bytes:
    eth = b"\xaa\xbb\xcc\xdd\xee\xff\x11\x22\x33\x44\x55\x66" + struct.pack("!H", ETH_P_IP)
    udp_len = 8 + len(payload)
    ip_total = 20 + udp_len
    ip_hdr = struct.pack(
        "!BBHHHBBH4s4s",
        0x45,
        0,
        ip_total,
        2,
        0,
        64,
        PROTO_UDP,
        0,
        socket.inet_aton(src_ip),
        socket.inet_aton(dst_ip),
    )
    udp_hdr = struct.pack("!HHHH", src_port, dst_port, udp_len, 0)
    return eth + ip_hdr + udp_hdr + payload


class TestPacketCaptureAndParser(unittest.TestCase):
    def test_parse_tcp_and_udp_payload_lengths_and_flags(self) -> None:
        syn_frame = _build_eth_ipv4_tcp("10.244.0.20", "10.244.0.30", 54321, 8080, TCP_SYN)
        pkt_syn = parse_ethernet_ipv4_packet(syn_frame, timestamp_us=1_000_000)
        assert pkt_syn is not None
        self.assertEqual(pkt_syn.protocol, PROTO_TCP)
        self.assertEqual(pkt_syn.payload_length, 0)
        self.assertFalse(pkt_syn.has_ack)

        data_frame = _build_eth_ipv4_tcp(
            "10.244.0.20",
            "10.244.0.30",
            54321,
            8080,
            TCP_ACK | TCP_PSH | TCP_URG,
            payload=b"GET /status HTTP/1.1\r\n\r\n",
        )
        pkt_data = parse_ethernet_ipv4_packet(data_frame, timestamp_us=1_005_000)
        assert pkt_data is not None
        self.assertEqual(pkt_data.payload_length, 24)
        self.assertTrue(pkt_data.has_ack)
        self.assertTrue(pkt_data.has_urg)

        udp_frame = _build_eth_ipv4_udp("10.244.0.20", "10.244.0.30", 40000, 8080, payload=b"A" * 516)
        pkt_udp = parse_ethernet_ipv4_packet(udp_frame, timestamp_us=2_000_000)
        assert pkt_udp is not None
        self.assertEqual(pkt_udp.protocol, PROTO_UDP)
        self.assertEqual(pkt_udp.payload_length, 516)
        self.assertFalse(pkt_udp.has_ack)

    def test_malformed_and_non_ipv4_handled_safely(self) -> None:
        arp_frame = b"\xff" * 12 + struct.pack("!H", 0x0806) + b"\x00" * 28
        self.assertIsNone(parse_ethernet_ipv4_packet(arp_frame, timestamp_us=100))

        with self.assertRaises(PacketParseError):
            parse_ipv4_packet(b"\x45\x00\x00", timestamp_us=100)


class TestFlowMonitorAndFeatureExtraction(unittest.TestCase):
    def test_exact_cicddos2019_14_feature_calculation_matches_row7_semantics(self) -> None:
        # Reproduces row 7 of dataset/splits/test.parquet:
        # 2 fwd packets (45 bytes each), 2 bwd packets (73 bytes each), duration = 20792 us
        monitor = FlowMonitor(idle_timeout_sec=2.0, flow_lifetime_sec=5.0, server_ports={8080})
        t0 = 10_000_000
        pkts = [
            CapturedPacket(t0, "10.0.0.1", "10.0.0.2", 50001, 8080, PROTO_UDP, 45, 0),
            CapturedPacket(t0 + 6_930, "10.0.0.2", "10.0.0.1", 8080, 50001, PROTO_UDP, 73, 0),
            CapturedPacket(t0 + 6_938, "10.0.0.1", "10.0.0.2", 50001, 8080, PROTO_UDP, 45, 0),
            CapturedPacket(t0 + 20_792, "10.0.0.2", "10.0.0.1", 8080, 50001, PROTO_UDP, 73, 0),
        ]
        for p in pkts:
            done = monitor.ingest_packet(p)
            self.assertEqual(done, [])

        completed = monitor.expire_flows(now_us=t0 + 2_500_000)
        self.assertEqual(len(completed), 1)
        extractor = CICFlowFeatureExtractor()
        feats = extractor.extract(completed[0])

        self.assertEqual(tuple(feats.keys()), MODEL_A_FEATURES)
        self.assertEqual(feats["Flow Duration"], 20792)
        self.assertEqual(feats["Total Backward Packets"], 2)
        self.assertAlmostEqual(feats["Total Length of Fwd Packets"], 90.0, places=3)
        self.assertAlmostEqual(feats["Flow Packets/s"], 4.0 / 0.020792, delta=0.05)
        self.assertAlmostEqual(feats["Flow Bytes/s"], 236.0 / 0.020792, delta=0.5)
        self.assertAlmostEqual(feats["Bwd Packets/s"], 2.0 / 0.020792, delta=0.05)
        self.assertAlmostEqual(feats["Packet Length Mean"], 56.2, delta=0.01)
        self.assertAlmostEqual(feats["Packet Length Std"], 15.33623, delta=0.01)
        self.assertAlmostEqual(feats["Max Packet Length"], 73.0, places=3)
        self.assertAlmostEqual(feats["Flow IAT Mean"], 20792.0 / 3.0, delta=0.05)
        self.assertAlmostEqual(feats["Flow IAT Max"], 20792 - 6938, delta=0.05)
        self.assertEqual(feats["Down/Up Ratio"], 1.0)
        self.assertEqual(feats["ACK Flag Count"], 0)
        self.assertEqual(feats["URG Flag Count"], 0)

    def test_bidirectional_separation_and_tcp_fin_rst_finalization(self) -> None:
        monitor = FlowMonitor(idle_timeout_sec=2.0, flow_lifetime_sec=5.0, fin_grace_sec=0.25, server_ports={8080})
        t0 = 1_000_000
        # Flow A: TCP handshake + HTTP request + response + FIN/FIN + trailing ACK
        flow_a_pkts = [
            parse_ethernet_ipv4_packet(_build_eth_ipv4_tcp("10.1.0.5", "10.1.0.9", 41000, 8080, TCP_SYN), t0),
            parse_ethernet_ipv4_packet(_build_eth_ipv4_tcp("10.1.0.9", "10.1.0.5", 8080, 41000, TCP_SYN | TCP_ACK), t0 + 500),
            parse_ethernet_ipv4_packet(_build_eth_ipv4_tcp("10.1.0.5", "10.1.0.9", 41000, 8080, TCP_ACK, b"GET /status"), t0 + 1200),
            parse_ethernet_ipv4_packet(_build_eth_ipv4_tcp("10.1.0.9", "10.1.0.5", 8080, 41000, TCP_ACK, b'{"status":"ok"}'), t0 + 4000),
            parse_ethernet_ipv4_packet(_build_eth_ipv4_tcp("10.1.0.5", "10.1.0.9", 41000, 8080, TCP_FIN | TCP_ACK), t0 + 5000),
            parse_ethernet_ipv4_packet(_build_eth_ipv4_tcp("10.1.0.9", "10.1.0.5", 8080, 41000, TCP_FIN | TCP_ACK), t0 + 5500),
            parse_ethernet_ipv4_packet(_build_eth_ipv4_tcp("10.1.0.5", "10.1.0.9", 41000, 8080, TCP_ACK), t0 + 5800),
        ]
        # Interleave Flow B (UDP flood)
        flow_b_pkt = parse_ethernet_ipv4_packet(
            _build_eth_ipv4_udp("10.1.0.6", "10.1.0.9", 42000, 8080, b"X" * 516),
            t0 + 2000,
        )
        assert flow_b_pkt is not None

        completed = []
        for idx, pkt in enumerate(flow_a_pkts):
            assert pkt is not None
            completed.extend(monitor.ingest_packet(pkt))
            if idx == 1:
                completed.extend(monitor.ingest_packet(flow_b_pkt))

        # Flow A stays in fin_grace_sec so trailing ACK is absorbed into Flow A (not a phantom 1-pkt flow)
        self.assertEqual(completed, [])
        completed = monitor.expire_flows(now_us=t0 + 5500 + 260_000)
        self.assertEqual(len(completed), 1)
        self.assertEqual(completed[0].termination_reason, "tcp_fin_both")
        self.assertEqual(completed[0].fwd_packets, 4)
        self.assertEqual(completed[0].bwd_packets, 3)
        self.assertEqual(monitor.stats()["active_flows"], 1)

        # RST finalizes Flow C after fin_grace_sec
        rst_pkt = parse_ethernet_ipv4_packet(_build_eth_ipv4_tcp("10.1.0.7", "10.1.0.9", 43000, 8080, TCP_RST), t0 + 6000)
        assert rst_pkt is not None
        self.assertEqual(monitor.ingest_packet(rst_pkt), [])
        rst_done = monitor.expire_flows(now_us=t0 + 6000 + 260_000)
        self.assertEqual(len(rst_done), 1)
        self.assertEqual(rst_done[0].termination_reason, "tcp_rst")

    def test_zero_duration_and_lifetime_timeout_handling(self) -> None:
        monitor = FlowMonitor(idle_timeout_sec=1.0, flow_lifetime_sec=2.0, server_ports={8080})
        t0 = 5_000_000
        # Two simultaneous packets (duration = 0)
        monitor.ingest_packet(CapturedPacket(t0, "10.2.0.1", "10.2.0.2", 50000, 8080, PROTO_UDP, 516, 0))
        monitor.ingest_packet(CapturedPacket(t0, "10.2.0.1", "10.2.0.2", 50000, 8080, PROTO_UDP, 516, 0))
        # Lifetime reached at t0 + 2_000_000
        done = monitor.expire_flows(now_us=t0 + 2_000_000)
        self.assertEqual(len(done), 1)
        feats = CICFlowFeatureExtractor().extract(done[0])
        self.assertEqual(feats["Flow Duration"], 0)
        self.assertTrue(math.isnan(feats["Flow Packets/s"]))
        self.assertTrue(math.isnan(feats["Flow Bytes/s"]))
        self.assertEqual(feats["Bwd Packets/s"], 0.0)


class TestModelAIntegration(unittest.TestCase):
    def test_matches_standalone_predict_flow_on_all_25_demo_flows(self) -> None:
        clf, features = predict_flow.load_model_and_features()
        service = ModelAInferenceService()
        demo_flows = json.loads((ROOT / "demo" / "test_flows.json").read_text(encoding="utf-8"))

        for rec in demo_flows:
            expected_res = predict_flow.classify_flow(rec, clf, features)
            actual_res = service.predict(rec)
            self.assertEqual(actual_res.label, expected_res["label"])
            self.assertEqual(actual_res.prediction, expected_res["prediction"])
            self.assertAlmostEqual(actual_res.attack_probability, expected_res["attack_probability"], places=7)

    def test_packet_to_feature_to_model_a_benign_and_attack(self) -> None:
        extractor = CICFlowFeatureExtractor()
        service = ModelAInferenceService()

        # 1. Benign bidirectional HTTP-like flow
        mon_b = FlowMonitor(idle_timeout_sec=1.0, flow_lifetime_sec=5.0, fin_grace_sec=0.0, server_ports={8080})
        t0 = 1_000_000
        benign_pkts = [
            CapturedPacket(t0, "10.244.0.2", "10.244.0.3", 51000, 8080, PROTO_TCP, 0, TCP_SYN),
            CapturedPacket(t0 + 400, "10.244.0.3", "10.244.0.2", 8080, 51000, PROTO_TCP, 0, TCP_SYN | TCP_ACK),
            CapturedPacket(t0 + 900, "10.244.0.2", "10.244.0.3", 51000, 8080, PROTO_TCP, 0, TCP_ACK),
            CapturedPacket(t0 + 1500, "10.244.0.2", "10.244.0.3", 51000, 8080, PROTO_TCP, 90, TCP_ACK | TCP_PSH),
            CapturedPacket(t0 + 12000, "10.244.0.3", "10.244.0.2", 8080, 51000, PROTO_TCP, 220, TCP_ACK | TCP_PSH),
            CapturedPacket(t0 + 25000, "10.244.0.2", "10.244.0.3", 51000, 8080, PROTO_TCP, 85, TCP_ACK | TCP_PSH),
            CapturedPacket(t0 + 38000, "10.244.0.3", "10.244.0.2", 8080, 51000, PROTO_TCP, 240, TCP_ACK | TCP_PSH),
            CapturedPacket(t0 + 42000, "10.244.0.2", "10.244.0.3", 51000, 8080, PROTO_TCP, 0, TCP_FIN | TCP_ACK),
            CapturedPacket(t0 + 42500, "10.244.0.3", "10.244.0.2", 8080, 51000, PROTO_TCP, 0, TCP_FIN | TCP_ACK),
        ]
        done_b = []
        for p in benign_pkts:
            done_b.extend(mon_b.ingest_packet(p))
        self.assertEqual(len(done_b), 1)
        pred_b = service.predict(extractor.extract(done_b[0]))
        self.assertEqual(pred_b.label, 0)
        self.assertEqual(pred_b.prediction, "BENIGN")

        # 2. High-rate unidirectional UDP DDoS flood flow
        mon_a = FlowMonitor(idle_timeout_sec=1.0, flow_lifetime_sec=5.0, server_ports={8080})
        for idx in range(200):
            mon_a.ingest_packet(
                CapturedPacket(t0 + idx * 50, "10.244.0.99", "10.244.0.3", 45555, 8080, PROTO_UDP, 516, 0)
            )
        done_a = mon_a.flush_all()
        self.assertEqual(len(done_a), 1)
        pred_a = service.predict(extractor.extract(done_a[0]))
        self.assertEqual(pred_a.label, 1)
        self.assertEqual(pred_a.prediction, "DDOS ATTACK")
        self.assertGreaterEqual(pred_a.attack_probability, 0.50)

    def test_invalid_feature_record_fails_safely(self) -> None:
        service = ModelAInferenceService()
        with self.assertRaises(ValueError):
            service.predict({"Flow Packets/s": 10.0})
        with self.assertRaises(ValueError):
            bad = {f: 1.0 for f in MODEL_A_FEATURES}
            bad["Flow Duration"] = -5
            service.predict(bad)
        with self.assertRaises(FeatureExtractionError):
            from src.ddos_detector.flow_monitor import CompletedFlow, FlowKey
            CICFlowFeatureExtractor().extract(
                CompletedFlow("bad", FlowKey("1.1.1.1", "2.2.2.2", 1, 2, 6), 10, 5, 0, 0, 0, 0, 0, 0.0, 0.0, 0, 0, 0, 0, False, False, "bad")
            )


if __name__ == "__main__":
    unittest.main()
