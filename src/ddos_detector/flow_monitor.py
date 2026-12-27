"""Five-tuple bidirectional network flow monitor with CIC-DDoS2019-compatible aggregation."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import threading
from typing import Dict, List, Optional, Set, Tuple

from src.ddos_detector.packet_capture import CapturedPacket, PROTO_TCP


log = logging.getLogger("ddos-gateway.flow-monitor")


@dataclass(frozen=True)
class FlowKey:
    """Directed five-tuple identifying a network flow (forward = first packet's direction)."""

    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    protocol: int

    def reverse(self) -> FlowKey:
        return FlowKey(
            src_ip=self.dst_ip,
            dst_ip=self.src_ip,
            src_port=self.dst_port,
            dst_port=self.src_port,
            protocol=self.protocol,
        )

    def canonical_pair(self) -> Tuple[str, int, str, int, int]:
        a = (self.src_ip, self.src_port)
        b = (self.dst_ip, self.dst_port)
        if a <= b:
            return (self.src_ip, self.src_port, self.dst_ip, self.dst_port, self.protocol)
        return (self.dst_ip, self.dst_port, self.src_ip, self.src_port, self.protocol)

    def label(self) -> str:
        proto_name = {6: "TCP", 17: "UDP", 1: "ICMP"}.get(self.protocol, str(self.protocol))
        return f"{self.src_ip}:{self.src_port}->{self.dst_ip}:{self.dst_port}/{proto_name}"


@dataclass(frozen=True)
class CompletedFlow:
    """Immutable snapshot of a finalized network flow ready for feature extraction."""

    flow_id: str
    flow_key: FlowKey
    first_ts_us: int
    last_ts_us: int
    fwd_packets: int
    bwd_packets: int
    fwd_payload_bytes: int
    bwd_payload_bytes: int
    pkt_stat_count: int
    pkt_stat_mean: float
    pkt_stat_m2: float
    max_payload_len: int
    iat_count: int
    iat_sum_us: int
    iat_max_us: int
    ack_seen: bool
    urg_seen: bool
    termination_reason: str

    @property
    def total_packets(self) -> int:
        return self.fwd_packets + self.bwd_packets

    @property
    def duration_us(self) -> int:
        return max(0, self.last_ts_us - self.first_ts_us)

    @property
    def pkt_length_std(self) -> float:
        if self.pkt_stat_count < 2:
            return 0.0
        variance = max(0.0, self.pkt_stat_m2 / float(self.pkt_stat_count - 1))
        return math.sqrt(variance)


class FlowRecord:
    """Mutable active five-tuple flow state using O(1) streaming statistics."""

    def __init__(self, flow_id: str, forward_key: FlowKey, first_pkt: CapturedPacket) -> None:
        self.flow_id = flow_id
        self.forward_key = forward_key
        self.first_ts_us = int(first_pkt.timestamp_us)
        self.last_ts_us = int(first_pkt.timestamp_us)
        self.prev_ts_us = int(first_pkt.timestamp_us)

        self.fwd_packets = 0
        self.bwd_packets = 0
        self.fwd_payload_bytes = 0
        self.bwd_payload_bytes = 0

        # CICFlowMeter BasicFlow initializes flowLengthStats with the first packet
        # and then updates stats inside addPacket() as well, yielding [p1, p1, p2, ..., pN].
        self.pkt_stat_count = 0
        self.pkt_stat_mean = 0.0
        self.pkt_stat_m2 = 0.0
        self.max_payload_len = 0

        self.iat_count = 0
        self.iat_sum_us = 0
        self.iat_max_us = 0

        self.ack_seen = False
        self.urg_seen = False
        self.fwd_fin_seen = False
        self.bwd_fin_seen = False
        self.rst_seen = False
        self.closing_ts_us: Optional[int] = None
        self.closing_reason: Optional[str] = None

        # Match CICFlowMeter constructor initial sample before first add_packet()
        self._push_length_stat(first_pkt.payload_length)
        self.add_packet(first_pkt, is_first=True)

    def _push_length_stat(self, length_val: int) -> None:
        x = float(max(0, length_val))
        self.pkt_stat_count += 1
        delta = x - self.pkt_stat_mean
        self.pkt_stat_mean += delta / float(self.pkt_stat_count)
        delta2 = x - self.pkt_stat_mean
        self.pkt_stat_m2 += delta * delta2
        if length_val > self.max_payload_len:
            self.max_payload_len = int(length_val)

    def add_packet(self, pkt: CapturedPacket, is_first: bool = False) -> None:
        ts = int(pkt.timestamp_us)
        if ts < self.last_ts_us:
            # Clamp out-of-order jitter to avoid negative IAT/duration
            ts = self.last_ts_us

        pkt_key = FlowKey(pkt.src_ip, pkt.dst_ip, pkt.src_port, pkt.dst_port, pkt.protocol)
        is_forward = pkt_key == self.forward_key
        if is_forward:
            self.fwd_packets += 1
            self.fwd_payload_bytes += max(0, int(pkt.payload_length))
        else:
            self.bwd_packets += 1
            self.bwd_payload_bytes += max(0, int(pkt.payload_length))

        self._push_length_stat(pkt.payload_length)

        if not is_first:
            iat = max(0, ts - self.prev_ts_us)
            self.iat_count += 1
            self.iat_sum_us += iat
            if iat > self.iat_max_us:
                self.iat_max_us = iat
            self.prev_ts_us = ts
            self.last_ts_us = ts

        if pkt.has_ack:
            self.ack_seen = True
        if pkt.has_urg:
            self.urg_seen = True
        if pkt.has_fin:
            if is_forward:
                self.fwd_fin_seen = True
            else:
                self.bwd_fin_seen = True
        if pkt.has_rst:
            self.rst_seen = True
            if self.closing_ts_us is None:
                self.closing_ts_us = ts
                self.closing_reason = "tcp_rst"
        elif self.fwd_fin_seen and self.bwd_fin_seen and self.closing_ts_us is None:
            self.closing_ts_us = ts
            self.closing_reason = "tcp_fin_both"

    def should_close_on_tcp(self) -> Optional[str]:
        if self.forward_key.protocol != PROTO_TCP:
            return None
        return self.closing_reason

    def to_completed(self, reason: str) -> CompletedFlow:
        return CompletedFlow(
            flow_id=self.flow_id,
            flow_key=self.forward_key,
            first_ts_us=self.first_ts_us,
            last_ts_us=self.last_ts_us,
            fwd_packets=self.fwd_packets,
            bwd_packets=self.bwd_packets,
            fwd_payload_bytes=self.fwd_payload_bytes,
            bwd_payload_bytes=self.bwd_payload_bytes,
            pkt_stat_count=self.pkt_stat_count,
            pkt_stat_mean=self.pkt_stat_mean,
            pkt_stat_m2=self.pkt_stat_m2,
            max_payload_len=self.max_payload_len,
            iat_count=self.iat_count,
            iat_sum_us=self.iat_sum_us,
            iat_max_us=self.iat_max_us,
            ack_seen=self.ack_seen,
            urg_seen=self.urg_seen,
            termination_reason=reason,
        )


class FlowMonitor:
    """Thread-safe five-tuple flow table with timeout and TCP lifecycle finalization."""

    def __init__(
        self,
        idle_timeout_sec: float = 2.0,
        flow_lifetime_sec: float = 15.0,
        unidirectional_flow_lifetime_sec: float = 3.0,
        unidirectional_min_packets: int = 10,
        fin_grace_sec: float = 0.25,
        server_ports: Optional[Set[int]] = None,
        max_active_flows: int = 50_000,
    ) -> None:
        if (
            idle_timeout_sec <= 0
            or flow_lifetime_sec <= 0
            or unidirectional_flow_lifetime_sec <= 0
            or fin_grace_sec < 0
        ):
            raise ValueError("Timeouts must be positive and fin_grace_sec >= 0")
        self.idle_timeout_us = int(idle_timeout_sec * 1_000_000)
        self.flow_lifetime_us = int(flow_lifetime_sec * 1_000_000)
        self.unidirectional_flow_lifetime_us = int(unidirectional_flow_lifetime_sec * 1_000_000)
        self.unidirectional_min_packets = int(unidirectional_min_packets)
        self.fin_grace_us = int(fin_grace_sec * 1_000_000)
        self.server_ports = set(server_ports) if server_ports else set()
        self.max_active_flows = int(max_active_flows)

        self._lock = threading.Lock()
        self._active: Dict[Tuple[str, int, str, int, int], FlowRecord] = {}
        self._seq_counter = 0

        self.packets_processed_total = 0
        self.flows_created_total = 0
        self.flows_completed_total = 0
        self.flows_evicted_total = 0

    def _is_unidirectional_flood_window(self, rec: FlowRecord, now_us: int) -> bool:
        return (
            rec.bwd_packets == 0
            and rec.fwd_packets >= self.unidirectional_min_packets
            and (now_us - rec.first_ts_us) >= self.unidirectional_flow_lifetime_us
        )

    def _determine_forward_key(self, pkt: CapturedPacket) -> FlowKey:
        raw_key = FlowKey(pkt.src_ip, pkt.dst_ip, pkt.src_port, pkt.dst_port, pkt.protocol)
        if self.server_ports:
            # If the server packet arrives first (e.g., mid-stream), keep client->server as forward.
            if pkt.src_port in self.server_ports and pkt.dst_port not in self.server_ports:
                return raw_key.reverse()
        return raw_key

    def _finalize_locked(
        self,
        canon_key: Tuple[str, int, str, int, int],
        reason: str,
    ) -> Optional[CompletedFlow]:
        rec = self._active.pop(canon_key, None)
        if rec is None:
            return None
        self.flows_completed_total += 1
        return rec.to_completed(reason=reason)

    def ingest_packet(self, pkt: CapturedPacket) -> List[CompletedFlow]:
        """Add one packet to the flow table; return any finalized flows."""
        if not pkt.src_ip or not pkt.dst_ip or pkt.payload_length < 0:
            raise ValueError(f"Invalid CapturedPacket: {pkt}")

        completed: List[CompletedFlow] = []
        raw_key = FlowKey(pkt.src_ip, pkt.dst_ip, pkt.src_port, pkt.dst_port, pkt.protocol)
        canon = raw_key.canonical_pair()

        with self._lock:
            self.packets_processed_total += 1
            rec = self._active.get(canon)

            # Rotate if existing flow exceeded FIN grace, flow_lifetime_us, or idle_timeout_us
            if rec is not None:
                if rec.closing_ts_us is not None and (pkt.timestamp_us - rec.closing_ts_us) >= self.fin_grace_us:
                    done = self._finalize_locked(canon, reason=rec.closing_reason or "tcp_close")
                    if done is not None:
                        completed.append(done)
                    rec = None
                elif self._is_unidirectional_flood_window(rec, pkt.timestamp_us):
                    done = self._finalize_locked(canon, reason="unidirectional_lifetime")
                    if done is not None:
                        completed.append(done)
                    rec = None
                elif (pkt.timestamp_us - rec.first_ts_us) >= self.flow_lifetime_us:
                    done = self._finalize_locked(canon, reason="flow_lifetime")
                    if done is not None:
                        completed.append(done)
                    rec = None
                elif (pkt.timestamp_us - rec.last_ts_us) >= self.idle_timeout_us:
                    done = self._finalize_locked(canon, reason="idle_timeout")
                    if done is not None:
                        completed.append(done)
                    rec = None

            if rec is None:
                if len(self._active) >= self.max_active_flows:
                    # Evict oldest flow under flood table pressure so memory stays bounded
                    oldest_key = min(self._active.keys(), key=lambda k: self._active[k].last_ts_us)
                    done = self._finalize_locked(oldest_key, reason="table_capacity_eviction")
                    if done is not None:
                        completed.append(done)
                    self.flows_evicted_total += 1

                self._seq_counter += 1
                fwd_key = self._determine_forward_key(pkt)
                flow_id = f"{fwd_key.label()}#{self._seq_counter}"
                rec = FlowRecord(flow_id=flow_id, forward_key=fwd_key, first_pkt=pkt)
                self._active[canon] = rec
                self.flows_created_total += 1
            else:
                rec.add_packet(pkt, is_first=False)

            tcp_reason = rec.should_close_on_tcp()
            if tcp_reason is not None and self.fin_grace_us == 0:
                done = self._finalize_locked(canon, reason=tcp_reason)
                if done is not None:
                    completed.append(done)

        return completed

    def expire_flows(self, now_us: int) -> List[CompletedFlow]:
        """Finalize all active flows whose FIN grace, idle timeout, or lifetime has elapsed."""
        completed: List[CompletedFlow] = []
        with self._lock:
            to_close: List[Tuple[Tuple[str, int, str, int, int], str]] = []
            for canon, rec in self._active.items():
                if rec.closing_ts_us is not None and (now_us - rec.closing_ts_us) >= self.fin_grace_us:
                    to_close.append((canon, rec.closing_reason or "tcp_close"))
                elif self._is_unidirectional_flood_window(rec, now_us):
                    to_close.append((canon, "unidirectional_lifetime"))
                elif (now_us - rec.first_ts_us) >= self.flow_lifetime_us:
                    to_close.append((canon, "flow_lifetime"))
                elif (now_us - rec.last_ts_us) >= self.idle_timeout_us:
                    to_close.append((canon, "idle_timeout"))
            for canon, reason in to_close:
                done = self._finalize_locked(canon, reason=reason)
                if done is not None:
                    completed.append(done)
        return completed

    def flush_all(self) -> List[CompletedFlow]:
        """Finalize all currently active flows (used on shutdown or deterministic tests)."""
        completed: List[CompletedFlow] = []
        with self._lock:
            for canon in list(self._active.keys()):
                done = self._finalize_locked(canon, reason="flush")
                if done is not None:
                    completed.append(done)
        return completed

    def active_flows_snapshot(self, limit: int = 100) -> List[dict]:
        with self._lock:
            items = sorted(self._active.values(), key=lambda r: r.last_ts_us, reverse=True)[:limit]
            return [
                {
                    "flow_id": r.flow_id,
                    "src_ip": r.forward_key.src_ip,
                    "src_port": r.forward_key.src_port,
                    "dst_ip": r.forward_key.dst_ip,
                    "dst_port": r.forward_key.dst_port,
                    "protocol": r.forward_key.protocol,
                    "fwd_packets": r.fwd_packets,
                    "bwd_packets": r.bwd_packets,
                    "fwd_payload_bytes": r.fwd_payload_bytes,
                    "bwd_payload_bytes": r.bwd_payload_bytes,
                    "duration_us": max(0, r.last_ts_us - r.first_ts_us),
                }
                for r in items
            ]

    def stats(self) -> dict:
        with self._lock:
            return {
                "active_flows": len(self._active),
                "packets_processed_total": self.packets_processed_total,
                "flows_created_total": self.flows_created_total,
                "flows_completed_total": self.flows_completed_total,
                "flows_evicted_total": self.flows_evicted_total,
                "idle_timeout_sec": self.idle_timeout_us / 1_000_000.0,
                "flow_lifetime_sec": self.flow_lifetime_us / 1_000_000.0,
                "unidirectional_flow_lifetime_sec": self.unidirectional_flow_lifetime_us / 1_000_000.0,
            }
