"""Task 1 Investigation: CICFlowMeter Reference Validation & False-Positive Root Cause Tests."""

from __future__ import annotations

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
from src.ddos_detector.feature_extractor import CICFlowFeatureExtractor, MODEL_A_FEATURES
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
    TCP_SYN,
    parse_ethernet_ipv4_packet,
    parse_ipv4_packet,
)


def reference_cicflowmeter_extract(packets: list[CapturedPacket], server_port: int = 8080) -> dict[str, float]:
    """Independent list-based reference implementation of CICFlowMeter BasicFlow equations."""
    assert packets, "packets must be non-empty"
    p0 = packets[0]
    if p0.src_port == server_port and p0.dst_port != server_port:
        fwd_tuple = (p0.dst_ip, p0.src_ip, p0.dst_port, p0.src_port, p0.protocol)
    else:
        fwd_tuple = (p0.src_ip, p0.dst_ip, p0.src_port, p0.dst_port, p0.protocol)

    timestamps = [p.timestamp_us for p in packets]
    duration_us = max(0, max(timestamps) - min(timestamps))
    iats = [max(0, timestamps[i] - timestamps[i - 1]) for i in range(1, len(timestamps))]

    fwd_pkts = 0
    bwd_pkts = 0
    fwd_bytes = 0
    bwd_bytes = 0
    # CICFlowMeter BasicFlow adds first packet payload in constructor and again in addPacket()
    flow_lengths = [p0.payload_length]
    ack_flag = 0
    urg_flag = 0

    for p in packets:
        if (p.src_ip, p.dst_ip, p.src_port, p.dst_port, p.protocol) == fwd_tuple:
            fwd_pkts += 1
            fwd_bytes += p.payload_length
        else:
            bwd_pkts += 1
            bwd_bytes += p.payload_length
        flow_lengths.append(p.payload_length)
        if p.has_ack:
            ack_flag = 1
        if p.has_urg:
            urg_flag = 1

    total_pkts = fwd_pkts + bwd_pkts
    total_bytes = fwd_bytes + bwd_bytes
    if duration_us > 0:
        dur_s = duration_us / 1_000_000.0
        flow_pps = total_pkts / dur_s
        flow_bps = total_bytes / dur_s
        bwd_pps = bwd_pkts / dur_s
    else:
        flow_pps = float("nan")
        flow_bps = float("nan")
        bwd_pps = float("nan") if bwd_pkts > 0 else 0.0

    arr = np.asarray(flow_lengths, dtype=np.float64)
    pkt_mean = float(np.mean(arr))
    pkt_std = float(np.std(arr, ddof=1)) if len(arr) >= 2 else 0.0
    pkt_max = float(np.max(arr))

    return {
        "Flow Packets/s": flow_pps,
        "Flow Bytes/s": flow_bps,
        "Packet Length Mean": pkt_mean,
        "Packet Length Std": pkt_std,
        "Max Packet Length": pkt_max,
        "Flow Duration": int(duration_us),
        "Flow IAT Mean": float(np.mean(iats)) if iats else 0.0,
        "Flow IAT Max": float(np.max(iats)) if iats else 0.0,
        "Total Backward Packets": int(bwd_pkts),
        "Bwd Packets/s": bwd_pps,
        "Total Length of Fwd Packets": float(fwd_bytes),
        "Down/Up Ratio": float(bwd_pkts // fwd_pkts) if fwd_pkts > 0 else 0.0,
        "ACK Flag Count": ack_flag,
        "URG Flag Count": urg_flag,
    }


def _make_8_traffic_cases() -> dict[str, tuple[list[CapturedPacket], int]]:
    t0 = 1_000_000
    c1 = [
        CapturedPacket(t0, "10.244.0.19", "10.244.0.20", 40001, 8080, PROTO_TCP, 0, TCP_SYN),
        CapturedPacket(t0 + 300, "10.244.0.20", "10.244.0.19", 8080, 40001, PROTO_TCP, 0, TCP_SYN | TCP_ACK),
        CapturedPacket(t0 + 500, "10.244.0.19", "10.244.0.20", 40001, 8080, PROTO_TCP, 0, TCP_ACK),
    ]
    for k in range(4):
        base = t0 + 1000 + k * 300_000
        c1.extend([
            CapturedPacket(base, "10.244.0.19", "10.244.0.20", 40001, 8080, PROTO_TCP, 118, TCP_ACK | TCP_PSH),
            CapturedPacket(base + 1000, "10.244.0.20", "10.244.0.19", 8080, 40001, PROTO_TCP, 4096, TCP_ACK | TCP_PSH),
            CapturedPacket(base + 1200, "10.244.0.19", "10.244.0.20", 40001, 8080, PROTO_TCP, 0, TCP_ACK),
        ])
    c1.extend([
        CapturedPacket(t0 + 1_200_000, "10.244.0.19", "10.244.0.20", 40001, 8080, PROTO_TCP, 0, TCP_FIN | TCP_ACK),
        CapturedPacket(t0 + 1_200_400, "10.244.0.20", "10.244.0.19", 8080, 40001, PROTO_TCP, 0, TCP_FIN | TCP_ACK),
        CapturedPacket(t0 + 1_200_600, "10.244.0.19", "10.244.0.20", 40001, 8080, PROTO_TCP, 0, TCP_ACK),
    ])

    c2_fast = [
        CapturedPacket(t0, "10.244.0.14", "10.244.0.16", 58486, 8080, PROTO_TCP, 0, TCP_SYN),
        CapturedPacket(t0 + 200, "10.244.0.16", "10.244.0.14", 8080, 58486, PROTO_TCP, 0, TCP_SYN | TCP_ACK),
        CapturedPacket(t0 + 400, "10.244.0.14", "10.244.0.16", 58486, 8080, PROTO_TCP, 0, TCP_ACK),
        CapturedPacket(t0 + 700, "10.244.0.14", "10.244.0.16", 58486, 8080, PROTO_TCP, 171, TCP_ACK | TCP_PSH),
        CapturedPacket(t0 + 6500, "10.244.0.16", "10.244.0.14", 8080, 58486, PROTO_TCP, 240, TCP_ACK | TCP_PSH),
        CapturedPacket(t0 + 6800, "10.244.0.14", "10.244.0.16", 58486, 8080, PROTO_TCP, 0, TCP_ACK),
        CapturedPacket(t0 + 7500, "10.244.0.14", "10.244.0.16", 58486, 8080, PROTO_TCP, 0, TCP_FIN | TCP_ACK),
        CapturedPacket(t0 + 7800, "10.244.0.16", "10.244.0.14", 8080, 58486, PROTO_TCP, 0, TCP_FIN | TCP_ACK),
        CapturedPacket(t0 + 8030, "10.244.0.14", "10.244.0.16", 58486, 8080, PROTO_TCP, 0, TCP_ACK),
    ]

    c2_wan = [
        CapturedPacket(t0, "10.244.0.14", "10.244.0.16", 58487, 8080, PROTO_TCP, 0, TCP_SYN),
        CapturedPacket(t0 + 20_000, "10.244.0.16", "10.244.0.14", 8080, 58487, PROTO_TCP, 0, TCP_SYN | TCP_ACK),
        CapturedPacket(t0 + 30_000, "10.244.0.14", "10.244.0.16", 58487, 8080, PROTO_TCP, 0, TCP_ACK),
        CapturedPacket(t0 + 35_000, "10.244.0.14", "10.244.0.16", 58487, 8080, PROTO_TCP, 171, TCP_ACK | TCP_PSH),
        CapturedPacket(t0 + 65_000, "10.244.0.16", "10.244.0.14", 8080, 58487, PROTO_TCP, 240, TCP_ACK | TCP_PSH),
        CapturedPacket(t0 + 70_000, "10.244.0.14", "10.244.0.16", 58487, 8080, PROTO_TCP, 0, TCP_ACK),
        CapturedPacket(t0 + 85_000, "10.244.0.14", "10.244.0.16", 58487, 8080, PROTO_TCP, 0, TCP_FIN | TCP_ACK),
        CapturedPacket(t0 + 95_000, "10.244.0.16", "10.244.0.14", 8080, 58487, PROTO_TCP, 0, TCP_FIN | TCP_ACK),
        CapturedPacket(t0 + 100_000, "10.244.0.14", "10.244.0.16", 58487, 8080, PROTO_TCP, 0, TCP_ACK),
    ]

    c3_small = [
        CapturedPacket(t0, "10.244.0.18", "10.244.0.17", 40694, 8080, PROTO_TCP, 0, TCP_SYN),
        CapturedPacket(t0 + 300, "10.244.0.17", "10.244.0.18", 8080, 40694, PROTO_TCP, 0, TCP_SYN | TCP_ACK),
        CapturedPacket(t0 + 500, "10.244.0.18", "10.244.0.17", 40694, 8080, PROTO_TCP, 0, TCP_ACK),
    ]
    for k in range(3):
        base = t0 + 1000 + k * 334_000
        c3_small.extend([
            CapturedPacket(base, "10.244.0.18", "10.244.0.17", 40694, 8080, PROTO_TCP, 117, TCP_ACK | TCP_PSH),
            CapturedPacket(base + 1000, "10.244.0.17", "10.244.0.18", 8080, 40694, PROTO_TCP, 244, TCP_ACK | TCP_PSH),
            CapturedPacket(base + 1200, "10.244.0.18", "10.244.0.17", 40694, 8080, PROTO_TCP, 0, TCP_ACK),
        ])
    c3_small.extend([
        CapturedPacket(t0 + 1_021_000, "10.244.0.18", "10.244.0.17", 40694, 8080, PROTO_TCP, 0, TCP_FIN | TCP_ACK),
        CapturedPacket(t0 + 1_021_400, "10.244.0.17", "10.244.0.18", 8080, 40694, PROTO_TCP, 0, TCP_FIN | TCP_ACK),
        CapturedPacket(t0 + 1_021_691, "10.244.0.18", "10.244.0.17", 40694, 8080, PROTO_TCP, 0, TCP_ACK),
    ])

    c4_large = [
        CapturedPacket(t0, "10.244.0.19", "10.244.0.20", 40004, 8080, PROTO_TCP, 0, TCP_SYN),
        CapturedPacket(t0 + 400, "10.244.0.20", "10.244.0.19", 8080, 40004, PROTO_TCP, 0, TCP_SYN | TCP_ACK),
        CapturedPacket(t0 + 700, "10.244.0.19", "10.244.0.20", 40004, 8080, PROTO_TCP, 0, TCP_ACK),
        CapturedPacket(t0 + 1200, "10.244.0.19", "10.244.0.20", 40004, 8080, PROTO_TCP, 120, TCP_ACK | TCP_PSH),
    ]
    for j in range(45):
        c4_large.append(CapturedPacket(t0 + 2000 + j * 500, "10.244.0.20", "10.244.0.19", 8080, 40004, PROTO_TCP, 1448, TCP_ACK | TCP_PSH))
        if j % 2 == 0:
            c4_large.append(CapturedPacket(t0 + 2200 + j * 500, "10.244.0.19", "10.244.0.20", 40004, 8080, PROTO_TCP, 0, TCP_ACK))
    c4_large.extend([
        CapturedPacket(t0 + 45_000, "10.244.0.19", "10.244.0.20", 40004, 8080, PROTO_TCP, 0, TCP_FIN | TCP_ACK),
        CapturedPacket(t0 + 45_400, "10.244.0.20", "10.244.0.19", 8080, 40004, PROTO_TCP, 0, TCP_FIN | TCP_ACK),
    ])

    c5_seq = [
        CapturedPacket(t0, "10.244.0.18", "10.244.0.17", 40695, 8080, PROTO_TCP, 0, TCP_SYN),
        CapturedPacket(t0 + 300, "10.244.0.17", "10.244.0.18", 8080, 40695, PROTO_TCP, 0, TCP_SYN | TCP_ACK),
        CapturedPacket(t0 + 500, "10.244.0.18", "10.244.0.17", 40695, 8080, PROTO_TCP, 0, TCP_ACK),
    ]
    for k in range(14):
        base = t0 + 1000 + k * 334_000
        c5_seq.extend([
            CapturedPacket(base, "10.244.0.18", "10.244.0.17", 40695, 8080, PROTO_TCP, 117, TCP_ACK | TCP_PSH),
            CapturedPacket(base + 1000, "10.244.0.17", "10.244.0.18", 8080, 40695, PROTO_TCP, 244, TCP_ACK | TCP_PSH),
            CapturedPacket(base + 1200, "10.244.0.18", "10.244.0.17", 40695, 8080, PROTO_TCP, 0, TCP_ACK),
        ])

    c7_short = [
        CapturedPacket(t0, "10.244.0.1", "10.244.0.16", 40236, 8080, PROTO_TCP, 0, TCP_SYN),
        CapturedPacket(t0 + 200, "10.244.0.16", "10.244.0.1", 8080, 40236, PROTO_TCP, 0, TCP_SYN | TCP_ACK),
        CapturedPacket(t0 + 400, "10.244.0.1", "10.244.0.16", 40236, 8080, PROTO_TCP, 0, TCP_ACK),
        CapturedPacket(t0 + 1000, "10.244.0.1", "10.244.0.16", 40236, 8080, PROTO_TCP, 0, TCP_FIN | TCP_ACK),
        CapturedPacket(t0 + 1300, "10.244.0.16", "10.244.0.1", 8080, 40236, PROTO_TCP, 0, TCP_FIN | TCP_ACK),
        CapturedPacket(t0 + 1500, "10.244.0.1", "10.244.0.16", 40236, 8080, PROTO_TCP, 0, TCP_ACK),
    ]

    c8_udp = [
        CapturedPacket(t0, "10.0.0.1", "10.0.0.2", 50001, 53, PROTO_UDP, 45, 0),
        CapturedPacket(t0 + 6930, "10.0.0.2", "10.0.0.1", 53, 50001, PROTO_UDP, 73, 0),
        CapturedPacket(t0 + 6938, "10.0.0.1", "10.0.0.2", 50001, 53, PROTO_UDP, 45, 0),
        CapturedPacket(t0 + 20792, "10.0.0.2", "10.0.0.1", 53, 50001, PROTO_UDP, 73, 0),
    ]

    return {
        "1_keepalive_download": (c1, 8080),
        "2a_conn_close_8ms": (c2_fast, 8080),
        "2b_conn_close_100ms": (c2_wan, 8080),
        "3_small_http_244B_1s": (c3_small, 8080),
        "4_large_download_64KB": (c4_large, 8080),
        "5_sequential_14_reqs": (c5_seq, 8080),
        "7_short_tcp_1.5ms": (c7_short, 8080),
        "8_benign_udp_dns": (c8_udp, 53),
    }


class TestCICFlowMeterValidationAndFP(unittest.TestCase):
    def test_live_extractor_matches_reference_cicflowmeter_on_all_cases(self) -> None:
        ext = CICFlowFeatureExtractor()
        for name, (pkts, srv_port) in _make_8_traffic_cases().items():
            mon = FlowMonitor(idle_timeout_sec=2.0, flow_lifetime_sec=5.0, fin_grace_sec=0.25, server_ports={srv_port})
            for p in pkts:
                mon.ingest_packet(p)
            done = mon.flush_all()
            self.assertEqual(len(done), 1, f"{name} produced {len(done)} flows")
            live_feats = ext.extract(done[0])
            ref_feats = reference_cicflowmeter_extract(pkts, server_port=srv_port)

            self.assertEqual(tuple(live_feats.keys()), MODEL_A_FEATURES)
            for feat in MODEL_A_FEATURES:
                lv = float(live_feats[feat])
                rv = float(ref_feats[feat])
                if math.isnan(rv):
                    self.assertTrue(math.isnan(lv), f"{name}/{feat}: expected NaN, got {lv}")
                else:
                    self.assertAlmostEqual(lv, rv, delta=max(1e-3, abs(rv) * 1e-5), msg=f"{name}/{feat}")

    def test_reproduces_model_a_domain_shift_false_positives_and_benign_cases(self) -> None:
        ext = CICFlowFeatureExtractor()
        svc = ModelAInferenceService()
        clf, features = predict_flow.load_model_and_features()

        results = {}
        for name, (pkts, srv_port) in _make_8_traffic_cases().items():
            mon = FlowMonitor(idle_timeout_sec=2.0, flow_lifetime_sec=5.0, fin_grace_sec=0.25, server_ports={srv_port})
            for p in pkts:
                mon.ingest_packet(p)
            feats = ext.extract(mon.flush_all()[0])
            pred = svc.predict(feats)
            standalone = predict_flow.classify_flow(feats, clf, features)
            self.assertEqual(pred.label, standalone["label"])
            self.assertAlmostEqual(pred.attack_probability, standalone["attack_probability"], places=7)
            results[name] = pred

        # Verified benign classifications (unchanged Model A)
        self.assertEqual(results["1_keepalive_download"].label, 0)
        self.assertEqual(results["2b_conn_close_100ms"].label, 0)
        self.assertEqual(results["4_large_download_64KB"].label, 0)
        self.assertEqual(results["5_sequential_14_reqs"].label, 0)
        self.assertEqual(results["8_benign_udp_dns"].label, 0)

        # Reproduced domain-shift false positives (valid features, unchanged Model A)
        self.assertEqual(results["2a_conn_close_8ms"].label, 1)
        self.assertGreater(results["2a_conn_close_8ms"].attack_probability, 0.90)
        self.assertEqual(results["3_small_http_244B_1s"].label, 1)
        self.assertEqual(results["7_short_tcp_1.5ms"].label, 1)

    def test_packet_edge_cases_options_padding_fragments_and_port_reuse(self) -> None:
        # 1. Ethernet 60B padded frame containing a 40B IPv4+TCP ACK (payload must be 0, not 6)
        ip_hdr = struct.pack(
            "!BBHHHBBH4s4s",
            0x45, 0, 40, 1, 0, 64, PROTO_TCP, 0,
            socket.inet_aton("10.1.0.1"), socket.inet_aton("10.1.0.2"),
        )
        tcp_hdr = struct.pack("!HHIIBBHHH", 50000, 8080, 1, 1, 5 << 4, TCP_ACK, 65535, 0, 0)
        padded_eth = b"\xaa" * 12 + struct.pack("!H", ETH_P_IP) + ip_hdr + tcp_hdr + (b"\x00" * 6)
        pkt_pad = parse_ethernet_ipv4_packet(padded_eth, timestamp_us=1000)
        assert pkt_pad is not None
        self.assertEqual(pkt_pad.payload_length, 0)

        # 2. IPv4 options (IHL=24) + TCP options (data_offset=32) with 10B payload
        ip_opt = struct.pack(
            "!BBHHHBBH4s4s",
            0x46, 0, 66, 2, 0, 64, PROTO_TCP, 0,
            socket.inet_aton("10.1.0.1"), socket.inet_aton("10.1.0.2"),
        ) + (b"\x01" * 4)
        tcp_opt = struct.pack("!HHIIBBHHH", 50001, 8080, 1, 1, 8 << 4, TCP_ACK | TCP_PSH, 65535, 0, 0) + (b"\x01" * 12)
        pkt_opt = parse_ipv4_packet(ip_opt + tcp_opt + b"0123456789", timestamp_us=2000)
        self.assertEqual(pkt_opt.payload_length, 10)

        # 3. Non-initial IPv4 fragment rejected safely
        frag_ip = struct.pack(
            "!BBHHHBBH4s4s",
            0x45, 0, 40, 3, 100, 64, PROTO_TCP, 0,
            socket.inet_aton("10.1.0.1"), socket.inet_aton("10.1.0.2"),
        ) + (b"\x00" * 20)
        with self.assertRaises(PacketParseError):
            parse_ipv4_packet(frag_ip, timestamp_us=3000)

        # 4. Port reuse after FIN grace period rotates cleanly inside ingest_packet()
        mon = FlowMonitor(idle_timeout_sec=2.0, flow_lifetime_sec=5.0, fin_grace_sec=0.25, server_ports={8080})
        t0 = 1_000_000
        for p in [
            CapturedPacket(t0, "10.1.0.1", "10.1.0.2", 51111, 8080, PROTO_TCP, 0, TCP_SYN),
            CapturedPacket(t0 + 1000, "10.1.0.2", "10.1.0.1", 8080, 51111, PROTO_TCP, 0, TCP_FIN | TCP_ACK),
            CapturedPacket(t0 + 1200, "10.1.0.1", "10.1.0.2", 51111, 8080, PROTO_TCP, 0, TCP_FIN | TCP_ACK),
        ]:
            self.assertEqual(mon.ingest_packet(p), [])
        # New SYN reusing same 5-tuple 300ms (>250ms fin_grace_sec) later rotates previous closed flow
        rotated = mon.ingest_packet(
            CapturedPacket(t0 + 301_200, "10.1.0.1", "10.1.0.2", 51111, 8080, PROTO_TCP, 0, TCP_SYN)
        )
        self.assertEqual(len(rotated), 1)
        self.assertEqual(rotated[0].termination_reason, "tcp_fin_both")
        self.assertEqual(mon.stats()["active_flows"], 1)


if __name__ == "__main__":
    unittest.main()
