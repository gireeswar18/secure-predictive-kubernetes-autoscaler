"""Packet capture and IPv4/TCP/UDP header parser for network flow monitoring.

Captures raw Layer-2 frames on Linux via AF_PACKET (CAP_NET_RAW) when running
in Kubernetes, and exposes deterministic pure-Python parsers for IPv4/TCP/UDP
packets so packet parsing and feature extraction can be unit-tested offline.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import socket
import struct
import threading
import time
from typing import Callable, Optional, Set


log = logging.getLogger("ddos-gateway.packet-capture")

ETH_HEADER_LEN = 14
ETH_P_IP = 0x0800
ETH_P_8021Q = 0x8100

PROTO_ICMP = 1
PROTO_TCP = 6
PROTO_UDP = 17

TCP_FIN = 0x01
TCP_SYN = 0x02
TCP_RST = 0x04
TCP_PSH = 0x08
TCP_ACK = 0x10
TCP_URG = 0x20


class PacketParseError(ValueError):
    """Raised when a raw packet buffer is truncated, malformed, or unsupported."""


@dataclass(frozen=True)
class CapturedPacket:
    """Normalized L3/L4 packet metadata used by the five-tuple FlowMonitor."""

    timestamp_us: int
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    protocol: int
    payload_length: int
    tcp_flags: int = 0
    total_ip_length: int = 0

    @property
    def has_ack(self) -> bool:
        return self.protocol == PROTO_TCP and bool(self.tcp_flags & TCP_ACK)

    @property
    def has_urg(self) -> bool:
        return self.protocol == PROTO_TCP and bool(self.tcp_flags & TCP_URG)

    @property
    def has_fin(self) -> bool:
        return self.protocol == PROTO_TCP and bool(self.tcp_flags & TCP_FIN)

    @property
    def has_rst(self) -> bool:
        return self.protocol == PROTO_TCP and bool(self.tcp_flags & TCP_RST)


def parse_ipv4_packet(raw_ip: bytes, timestamp_us: int) -> CapturedPacket:
    """Parse a raw IPv4 packet into a CapturedPacket with exact L4 payload length.

    Matches CICFlowMeter semantics where packet length statistics use L4 payload
    bytes (`ip_total_len - ip_header_len - l4_header_len`), so pure TCP handshakes
    (SYN/ACK/FIN with no data) contribute payload_length = 0.
    """
    if len(raw_ip) < 20:
        raise PacketParseError(f"Truncated IPv4 header: {len(raw_ip)} bytes")

    ver_ihl = raw_ip[0]
    version = ver_ihl >> 4
    ihl = (ver_ihl & 0x0F) * 4
    if version != 4 or ihl < 20 or len(raw_ip) < ihl:
        raise PacketParseError(f"Invalid IPv4 header: version={version}, ihl={ihl}, len={len(raw_ip)}")

    total_len = struct.unpack("!H", raw_ip[2:4])[0]
    if total_len < ihl:
        raise PacketParseError(f"IPv4 total_len ({total_len}) < ihl ({ihl})")
    effective_len = min(len(raw_ip), total_len)
    if effective_len < ihl:
        raise PacketParseError(f"Truncated IPv4 payload: {effective_len} < {ihl}")

    # Ignore non-initial IP fragments because L4 ports are unavailable
    frag_field = struct.unpack("!H", raw_ip[6:8])[0]
    frag_offset = frag_field & 0x1FFF
    if frag_offset != 0:
        raise PacketParseError(f"Unsupported non-zero IPv4 fragment offset: {frag_offset}")

    proto = raw_ip[9]
    src_ip = socket.inet_ntoa(raw_ip[12:16])
    dst_ip = socket.inet_ntoa(raw_ip[16:20])
    l4 = raw_ip[ihl:effective_len]

    if proto == PROTO_TCP:
        if len(l4) < 20:
            raise PacketParseError(f"Truncated TCP header: {len(l4)} bytes")
        src_port, dst_port = struct.unpack("!HH", l4[0:4])
        data_offset = (l4[12] >> 4) * 4
        if data_offset < 20 or len(l4) < data_offset:
            raise PacketParseError(f"Invalid TCP data offset: {data_offset} (l4={len(l4)})")
        tcp_flags = l4[13]
        payload_len = max(0, (total_len - ihl) - data_offset)
        return CapturedPacket(
            timestamp_us=int(timestamp_us),
            src_ip=src_ip,
            dst_ip=dst_ip,
            src_port=src_port,
            dst_port=dst_port,
            protocol=PROTO_TCP,
            payload_length=payload_len,
            tcp_flags=tcp_flags,
            total_ip_length=total_len,
        )

    if proto == PROTO_UDP:
        if len(l4) < 8:
            raise PacketParseError(f"Truncated UDP header: {len(l4)} bytes")
        src_port, dst_port, udp_len = struct.unpack("!HHH", l4[0:6])
        if udp_len < 8:
            raise PacketParseError(f"Invalid UDP length: {udp_len}")
        payload_len = max(0, min(udp_len, total_len - ihl) - 8)
        return CapturedPacket(
            timestamp_us=int(timestamp_us),
            src_ip=src_ip,
            dst_ip=dst_ip,
            src_port=src_port,
            dst_port=dst_port,
            protocol=PROTO_UDP,
            payload_length=payload_len,
            tcp_flags=0,
            total_ip_length=total_len,
        )

    if proto == PROTO_ICMP:
        if len(l4) < 8:
            raise PacketParseError(f"Truncated ICMP header: {len(l4)} bytes")
        payload_len = max(0, (total_len - ihl) - 8)
        return CapturedPacket(
            timestamp_us=int(timestamp_us),
            src_ip=src_ip,
            dst_ip=dst_ip,
            src_port=0,
            dst_port=0,
            protocol=PROTO_ICMP,
            payload_length=payload_len,
            tcp_flags=0,
            total_ip_length=total_len,
        )

    raise PacketParseError(f"Unsupported IPv4 protocol: {proto}")


def parse_ethernet_ipv4_packet(frame: bytes, timestamp_us: int) -> Optional[CapturedPacket]:
    """Parse an Ethernet II frame; returns None for non-IPv4 frames (e.g. ARP/IPv6)."""
    if len(frame) < ETH_HEADER_LEN:
        raise PacketParseError(f"Truncated Ethernet frame: {len(frame)} bytes")
    ethertype = struct.unpack("!H", frame[12:14])[0]
    offset = ETH_HEADER_LEN
    if ethertype == ETH_P_8021Q:
        if len(frame) < ETH_HEADER_LEN + 4:
            raise PacketParseError("Truncated 802.1Q VLAN tag")
        ethertype = struct.unpack("!H", frame[16:18])[0]
        offset += 4
    if ethertype != ETH_P_IP:
        return None
    return parse_ipv4_packet(frame[offset:], timestamp_us=timestamp_us)


def _extract_kernel_timestamp_us(ancdata) -> Optional[int]:
    """Read SO_TIMESTAMPNS (sec, nsec) ancillary data if supported by the OS."""
    so_timestampns = getattr(socket, "SO_TIMESTAMPNS", None)
    if so_timestampns is None:
        return None
    for cmsg_level, cmsg_type, cmsg_data in ancdata:
        if cmsg_level == socket.SOL_SOCKET and cmsg_type == so_timestampns and len(cmsg_data) >= 16:
            sec, nsec = struct.unpack("=ll", cmsg_data[:16])
            return int(sec) * 1_000_000 + int(nsec) // 1_000
    return None


class AfPacketCapturer:
    """Live Linux AF_PACKET raw-socket packet capturer for gateway ingress."""

    def __init__(
        self,
        interface: str = "eth0",
        monitored_ports: Optional[Set[int]] = None,
        local_ips: Optional[Set[str]] = None,
        on_packet: Optional[Callable[[CapturedPacket], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.interface = interface
        self.monitored_ports = set(monitored_ports) if monitored_ports else {8080}
        self.local_ips = set(local_ips) if local_ips else set()
        self.on_packet = on_packet
        self.on_error = on_error

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._sock: Optional[socket.socket] = None

        self._lock = threading.Lock()
        self.packets_captured_total = 0
        self.packets_ignored_total = 0
        self.malformed_packets_total = 0
        self.capture_errors_total = 0
        self.running = False

    def _is_relevant_packet(self, pkt: CapturedPacket) -> bool:
        """Keep only gateway ingress/egress packets on monitored_ports.

        When local_ips is provided, ensures we only capture the client <-> gateway
        ingress leg (local gateway IP with local port in monitored_ports), avoiding
        mixing the gateway's outbound backend socket leg into the ingress flows.
        """
        if pkt.src_ip == "127.0.0.1" and pkt.dst_ip == "127.0.0.1":
            return False
        if pkt.src_port not in self.monitored_ports and pkt.dst_port not in self.monitored_ports:
            return False
        if self.local_ips:
            is_inbound = pkt.dst_ip in self.local_ips and pkt.dst_port in self.monitored_ports
            is_outbound = pkt.src_ip in self.local_ips and pkt.src_port in self.monitored_ports
            return is_inbound or is_outbound
        return True

    def start(self) -> None:
        if not hasattr(socket, "AF_PACKET"):
            raise RuntimeError("AF_PACKET raw packet capture is only supported on Linux.")
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        sock = socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.ntohs(0x0003))
        sock.bind((self.interface, 0))
        sock.settimeout(0.5)
        so_timestampns = getattr(socket, "SO_TIMESTAMPNS", None)
        if so_timestampns is not None:
            try:
                sock.setsockopt(socket.SOL_SOCKET, so_timestampns, 1)
            except OSError:
                pass
        self._sock = sock
        self._thread = threading.Thread(target=self._capture_loop, daemon=True, name="af-packet-capture")
        self._thread.start()

    def _capture_loop(self) -> None:
        assert self._sock is not None
        with self._lock:
            self.running = True
        try:
            while not self._stop_event.is_set():
                try:
                    frame, ancdata, _flags, _addr = self._sock.recvmsg(65535, 1024)
                except socket.timeout:
                    continue
                except OSError as exc:
                    if self._stop_event.is_set():
                        break
                    with self._lock:
                        self.capture_errors_total += 1
                    if self.on_error:
                        self.on_error(f"Socket recvmsg error: {exc}")
                    continue

                ts_us = _extract_kernel_timestamp_us(ancdata)
                if ts_us is None:
                    ts_us = time.time_ns() // 1_000

                try:
                    pkt = parse_ethernet_ipv4_packet(frame, timestamp_us=ts_us)
                except PacketParseError as exc:
                    with self._lock:
                        self.malformed_packets_total += 1
                    if self.on_error:
                        self.on_error(f"Malformed packet dropped: {exc}")
                    continue

                if pkt is None or not self._is_relevant_packet(pkt):
                    with self._lock:
                        self.packets_ignored_total += 1
                    continue

                with self._lock:
                    self.packets_captured_total += 1
                if self.on_packet:
                    self.on_packet(pkt)
        finally:
            with self._lock:
                self.running = False
            if self._sock is not None:
                try:
                    self._sock.close()
                except OSError:
                    pass
                self._sock = None

    def stop(self) -> None:
        self._stop_event.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def stats(self) -> dict:
        with self._lock:
            return {
                "interface": self.interface,
                "running": self.running,
                "monitored_ports": sorted(self.monitored_ports),
                "packets_captured_total": self.packets_captured_total,
                "packets_ignored_total": self.packets_ignored_total,
                "malformed_packets_total": self.malformed_packets_total,
                "capture_errors_total": self.capture_errors_total,
            }
