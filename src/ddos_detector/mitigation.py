"""Flow-level and sliding-window source-IP DDoS mitigation manager with audit logging."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import logging
import socket
import subprocess
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple


log = logging.getLogger("ddos-gateway.mitigation")


def _utc_iso(epoch_sec: float) -> str:
    return datetime.fromtimestamp(epoch_sec, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


IptablesRunner = Callable[[Sequence[str]], subprocess.CompletedProcess[str]]


def _default_iptables_runner(cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(cmd),
        capture_output=True,
        text=True,
        timeout=2.0,
        check=False,
    )


@dataclass(frozen=True)
class BlockEntry:
    """Active block rule for either an exact flow or a source IP."""

    scope: str  # "flow" or "source_ip"
    key_str: str
    flow_id: str
    src_ip: str
    src_port: Optional[int]
    protocol: Optional[int]
    attack_probability: float
    blocked_at_epoch: float
    expires_at_epoch: float
    reason: str
    triggering_flow_ids: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scope": self.scope,
            "key": self.key_str,
            "flow_id": self.flow_id,
            "src_ip": self.src_ip,
            "src_port": self.src_port,
            "protocol": self.protocol,
            "attack_probability": round(self.attack_probability, 6),
            "blocked_at_iso": _utc_iso(self.blocked_at_epoch),
            "expires_at_iso": _utc_iso(self.expires_at_epoch),
            "reason": self.reason,
            "triggering_flow_ids": list(self.triggering_flow_ids),
        }


@dataclass(frozen=True)
class AttackObservation:
    """One recorded Model A attack classification in the per-source sliding window."""

    flow_id: str
    timestamp_epoch: float
    attack_probability: float


@dataclass(frozen=True)
class DetectionAuditEvent:
    """Immutable audit record separating Model A classification from flow/IP mitigation."""

    timestamp_iso: str
    flow_id: str
    src_ip: str
    src_port: int
    dst_ip: str
    dst_port: int
    protocol: int
    termination_reason: str
    fwd_packets: int
    bwd_packets: int
    duration_us: int
    features: Dict[str, Any]
    prediction: str
    label: int
    attack_probability: float
    flow_mitigation_action: str
    source_ip_mitigation_action: str
    mitigation_action: str
    window_attack_count: int
    source_block_threshold: int
    triggering_flow_ids: List[str]
    blocked_until_iso: Optional[str]


class MitigationManager:
    """Separates truthful Model A classification from tiered flow and source-IP blocking.

    Policy:
    1. Every completed flow retains its exact Model A prediction (`BENIGN` / `DDOS ATTACK`).
    2. A single `DDOS ATTACK` blocks only that exact flow `(src_ip, src_port, protocol)`
       and terminates matching active persistent sockets without blocking unrelated ports.
    3. Source-IP-wide blocking is triggered only when `>= source_block_threshold` distinct
       attack `flow_id`s from `src_ip` occur within `source_block_window_sec`.
    """

    IPTABLES_CHAIN = "DDOS_GATEWAY_BLOCK"

    def __init__(
        self,
        *,
        flow_block_ttl_sec: float = 30.0,
        source_block_ttl_sec: float = 30.0,
        source_block_threshold: int = 3,
        source_block_window_sec: float = 30.0,
        enable_source_ip_blocking: bool = True,
        enable_iptables: bool = False,
        protected_port: int = 8080,
        max_events: int = 500,
        time_fn: Optional[Callable[[], float]] = None,
        iptables_runner: Optional[IptablesRunner] = None,
        # Backward-compatible aliases for existing tests/callers
        block_ttl_sec: Optional[float] = None,
        block_source_ip: Optional[bool] = None,
    ) -> None:
        if block_ttl_sec is not None:
            flow_block_ttl_sec = block_ttl_sec
            source_block_ttl_sec = block_ttl_sec
        if block_source_ip is not None:
            enable_source_ip_blocking = block_source_ip

        if flow_block_ttl_sec <= 0 or source_block_ttl_sec <= 0:
            raise ValueError("Block TTLs must be positive")
        if source_block_threshold < 1:
            raise ValueError("source_block_threshold must be >= 1")
        if source_block_window_sec <= 0:
            raise ValueError("source_block_window_sec must be positive")

        self.flow_block_ttl_sec = float(flow_block_ttl_sec)
        self.source_block_ttl_sec = float(source_block_ttl_sec)
        self.source_block_threshold = int(source_block_threshold)
        self.source_block_window_sec = float(source_block_window_sec)
        self.enable_source_ip_blocking = bool(enable_source_ip_blocking)
        self.enable_iptables = bool(enable_iptables)
        self.protected_port = int(protected_port)
        self._time_fn = time_fn or time.time
        self._iptables_runner = iptables_runner or _default_iptables_runner

        self._lock = threading.Lock()
        self._blocked_flows: Dict[Tuple[str, int, int], BlockEntry] = {}
        self._blocked_ips: Dict[str, BlockEntry] = {}
        self._iptables_flows: set[Tuple[str, int, int]] = set()
        self._iptables_ips: set[str] = set()
        self._attack_windows: Dict[str, Deque[AttackObservation]] = {}
        self._active_sockets: Dict[Tuple[str, int], set[socket.socket]] = {}
        self._events: Deque[DetectionAuditEvent] = deque(maxlen=max_events)

        self.flow_blocks_total = 0
        self.source_ip_blocks_total = 0
        self.duplicate_flow_classifications_total = 0

        if self.enable_iptables:
            self._init_iptables_chain()

    @staticmethod
    def _proto_name(proto: int) -> Optional[str]:
        return {6: "tcp", 17: "udp"}.get(int(proto))

    def _run_iptables(self, args: List[str]) -> bool:
        try:
            proc = self._iptables_runner(["iptables", *args])
            if proc.returncode != 0:
                log.warning("iptables %s failed: %s", " ".join(args), (proc.stderr or "").strip())
                return False
            return True
        except OSError as exc:
            log.warning("iptables unavailable: %s", exc)
            return False

    def _init_iptables_chain(self) -> None:
        self._run_iptables(["-N", self.IPTABLES_CHAIN])
        chk = self._iptables_runner(["iptables", "-C", "INPUT", "-j", self.IPTABLES_CHAIN])
        if chk.returncode != 0:
            self._run_iptables(["-I", "INPUT", "1", "-j", self.IPTABLES_CHAIN])

    def _add_iptables_flow_drop(self, src_ip: str, src_port: int, protocol: int) -> None:
        key = (src_ip, int(src_port), int(protocol))
        if not self.enable_iptables or key in self._iptables_flows:
            return
        pname = self._proto_name(protocol)
        if pname is None or src_port <= 0:
            return
        if self._run_iptables(
            [
                "-A",
                self.IPTABLES_CHAIN,
                "-s",
                src_ip,
                "-p",
                pname,
                "--sport",
                str(int(src_port)),
                "--dport",
                str(self.protected_port),
                "-j",
                "DROP",
            ]
        ):
            self._iptables_flows.add(key)

    def _remove_iptables_flow_drop(self, src_ip: str, src_port: int, protocol: int) -> None:
        key = (src_ip, int(src_port), int(protocol))
        if not self.enable_iptables or key not in self._iptables_flows:
            return
        pname = self._proto_name(protocol)
        if pname is not None and src_port > 0:
            self._run_iptables(
                [
                    "-D",
                    self.IPTABLES_CHAIN,
                    "-s",
                    src_ip,
                    "-p",
                    pname,
                    "--sport",
                    str(int(src_port)),
                    "--dport",
                    str(self.protected_port),
                    "-j",
                    "DROP",
                ]
            )
        self._iptables_flows.discard(key)

    def _add_iptables_ip_drop(self, src_ip: str) -> None:
        if not self.enable_iptables or src_ip in self._iptables_ips:
            return
        ok_tcp = self._run_iptables(
            ["-A", self.IPTABLES_CHAIN, "-s", src_ip, "-p", "tcp", "--dport", str(self.protected_port), "-j", "DROP"]
        )
        ok_udp = self._run_iptables(
            ["-A", self.IPTABLES_CHAIN, "-s", src_ip, "-p", "udp", "--dport", str(self.protected_port), "-j", "DROP"]
        )
        if ok_tcp or ok_udp:
            self._iptables_ips.add(src_ip)

    def _remove_iptables_ip_drop(self, src_ip: str) -> None:
        if not self.enable_iptables or src_ip not in self._iptables_ips:
            return
        for proto in ("tcp", "udp"):
            self._run_iptables(
                ["-D", self.IPTABLES_CHAIN, "-s", src_ip, "-p", proto, "--dport", str(self.protected_port), "-j", "DROP"]
            )
        self._iptables_ips.discard(src_ip)

    def register_connection(self, client_ip: str, client_port: int, sock: socket.socket) -> None:
        key = (client_ip, int(client_port))
        with self._lock:
            self._active_sockets.setdefault(key, set()).add(sock)

    def unregister_connection(self, client_ip: str, client_port: int, sock: socket.socket) -> None:
        key = (client_ip, int(client_port))
        with self._lock:
            socks = self._active_sockets.get(key)
            if socks:
                socks.discard(sock)
                if not socks:
                    del self._active_sockets[key]

    def _purge_expired_locked(self, now_epoch: float) -> None:
        expired_flows = [k for k, v in self._blocked_flows.items() if v.expires_at_epoch <= now_epoch]
        for k in expired_flows:
            del self._blocked_flows[k]
            self._remove_iptables_flow_drop(k[0], k[1], k[2])

        expired_ips = [ip for ip, v in self._blocked_ips.items() if v.expires_at_epoch <= now_epoch]
        for ip in expired_ips:
            del self._blocked_ips[ip]
            self._remove_iptables_ip_drop(ip)

        cutoff = now_epoch - self.source_block_window_sec
        for ip in list(self._attack_windows.keys()):
            win = self._attack_windows[ip]
            while win and win[0].timestamp_epoch < cutoff:
                win.popleft()
            if not win:
                del self._attack_windows[ip]

    def purge_expired(self) -> None:
        with self._lock:
            self._purge_expired_locked(self._time_fn())

    def record_classification(
        self,
        *,
        flow_id: str,
        src_ip: str,
        src_port: int,
        dst_ip: str,
        dst_port: int,
        protocol: int,
        termination_reason: str,
        fwd_packets: int,
        bwd_packets: int,
        duration_us: int,
        features: Dict[str, Any],
        prediction: str,
        label: int,
        attack_probability: float,
    ) -> DetectionAuditEvent:
        now = self._time_fn()
        blocked_until_iso: Optional[str] = None
        flow_action = "ALLOW_BENIGN"
        ip_action = "NONE"
        summary_action = "ALLOW_BENIGN"
        triggering_flow_ids: List[str] = []
        window_count = 0

        sockets_to_close: List[socket.socket] = []
        with self._lock:
            self._purge_expired_locked(now)
            win = self._attack_windows.get(src_ip)
            window_count = len(win) if win else 0

            if label == 1:
                # 1. Flow-level blocking (exact 5-tuple flow only)
                flow_expires = now + self.flow_block_ttl_sec
                blocked_until_iso = _utc_iso(flow_expires)
                flow_key = (src_ip, int(src_port), int(protocol))
                flow_reason = (
                    f"Model A classified flow {flow_id} as DDOS ATTACK (p={attack_probability:.4f}); "
                    f"blocking exact flow only."
                )
                if flow_key not in self._blocked_flows:
                    self.flow_blocks_total += 1
                self._blocked_flows[flow_key] = BlockEntry(
                    scope="flow",
                    key_str=f"{src_ip}:{src_port}/{protocol}",
                    flow_id=flow_id,
                    src_ip=src_ip,
                    src_port=int(src_port),
                    protocol=int(protocol),
                    attack_probability=attack_probability,
                    blocked_at_epoch=now,
                    expires_at_epoch=flow_expires,
                    reason=flow_reason,
                    triggering_flow_ids=(flow_id,),
                )
                self._add_iptables_flow_drop(src_ip, int(src_port), int(protocol))
                flow_action = "BLOCK_FLOW"

                # Close active persistent sockets belonging ONLY to this exact TCP flow tuple
                if int(protocol) == 6:
                    flow_socks = self._active_sockets.get((src_ip, int(src_port)))
                    if flow_socks:
                        sockets_to_close.extend(list(flow_socks))

                # 2. Sliding-window repeated-attack tracking (deduplicated by flow_id)
                if win is None:
                    win = deque()
                    self._attack_windows[src_ip] = win

                if any(obs.flow_id == flow_id for obs in win):
                    self.duplicate_flow_classifications_total += 1
                else:
                    win.append(
                        AttackObservation(
                            flow_id=flow_id,
                            timestamp_epoch=now,
                            attack_probability=float(attack_probability),
                        )
                    )

                window_count = len(win)
                triggering_flow_ids = [obs.flow_id for obs in win]

                # 3. Source-IP-level blocking only when threshold is met within window
                if self.enable_source_ip_blocking and window_count >= self.source_block_threshold:
                    ip_expires = now + self.source_block_ttl_sec
                    blocked_until_iso = _utc_iso(ip_expires)
                    ip_reason = (
                        f"Repeated-attack threshold met for {src_ip}: {window_count}/{self.source_block_threshold} "
                        f"distinct attack flows within {self.source_block_window_sec:.0f}s "
                        f"(flows={', '.join(triggering_flow_ids)})"
                    )
                    already_ip_blocked = src_ip in self._blocked_ips
                    if not already_ip_blocked:
                        self.source_ip_blocks_total += 1
                    self._blocked_ips[src_ip] = BlockEntry(
                        scope="source_ip",
                        key_str=src_ip,
                        flow_id=flow_id,
                        src_ip=src_ip,
                        src_port=None,
                        protocol=None,
                        attack_probability=attack_probability,
                        blocked_at_epoch=now,
                        expires_at_epoch=ip_expires,
                        reason=ip_reason,
                        triggering_flow_ids=tuple(triggering_flow_ids),
                    )
                    self._add_iptables_ip_drop(src_ip)
                    ip_action = "ALREADY_BLOCKED_SOURCE_IP" if already_ip_blocked else "BLOCK_SOURCE_IP"
                    summary_action = "BLOCK_FLOW_AND_SOURCE_IP"

                    # Terminate all active persistent sockets from this malicious source IP
                    for (c_ip, _c_port), socks in list(self._active_sockets.items()):
                        if c_ip == src_ip:
                            sockets_to_close.extend(list(socks))
                else:
                    summary_action = "BLOCK_FLOW_ONLY"

            event = DetectionAuditEvent(
                timestamp_iso=_utc_iso(now),
                flow_id=flow_id,
                src_ip=src_ip,
                src_port=int(src_port),
                dst_ip=dst_ip,
                dst_port=int(dst_port),
                protocol=int(protocol),
                termination_reason=termination_reason,
                fwd_packets=int(fwd_packets),
                bwd_packets=int(bwd_packets),
                duration_us=int(duration_us),
                features=dict(features),
                prediction=prediction,
                label=int(label),
                attack_probability=round(float(attack_probability), 6),
                flow_mitigation_action=flow_action,
                source_ip_mitigation_action=ip_action,
                mitigation_action=summary_action,
                window_attack_count=window_count,
                source_block_threshold=self.source_block_threshold,
                triggering_flow_ids=triggering_flow_ids,
                blocked_until_iso=blocked_until_iso,
            )
            self._events.appendleft(event)

        for sock in set(sockets_to_close):
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass

        return event

    def check_request_blocked(
        self,
        client_ip: str,
        client_port: int,
        protocol: int = 6,
    ) -> Optional[BlockEntry]:
        """Return active BlockEntry if exact flow or source IP is currently blocked."""
        now = self._time_fn()
        with self._lock:
            self._purge_expired_locked(now)
            flow_entry = self._blocked_flows.get((client_ip, int(client_port), int(protocol)))
            if flow_entry is not None:
                return flow_entry
            if self.enable_source_ip_blocking:
                return self._blocked_ips.get(client_ip)
            return None

    def unblock(self, src_ip: Optional[str] = None) -> int:
        """Clear a specific source IP (and its flows/window) or all active blocks."""
        removed = 0
        with self._lock:
            if src_ip is None:
                removed = len(self._blocked_flows) + len(self._blocked_ips)
                for fk in list(self._blocked_flows.keys()):
                    self._remove_iptables_flow_drop(fk[0], fk[1], fk[2])
                for ip in list(self._blocked_ips.keys()):
                    self._remove_iptables_ip_drop(ip)
                self._blocked_flows.clear()
                self._blocked_ips.clear()
                self._attack_windows.clear()
            else:
                flow_keys = [k for k in self._blocked_flows if k[0] == src_ip]
                for k in flow_keys:
                    del self._blocked_flows[k]
                    self._remove_iptables_flow_drop(k[0], k[1], k[2])
                    removed += 1
                if src_ip in self._blocked_ips:
                    del self._blocked_ips[src_ip]
                    self._remove_iptables_ip_drop(src_ip)
                    removed += 1
                self._attack_windows.pop(src_ip, None)
        return removed

    def active_blocks(self) -> Dict[str, Any]:
        now = self._time_fn()
        with self._lock:
            self._purge_expired_locked(now)
            return {
                "blocked_flows": [b.to_dict() for b in self._blocked_flows.values()],
                "blocked_ips": [b.to_dict() for b in self._blocked_ips.values()],
                "attack_windows": {
                    ip: [
                        {
                            "flow_id": o.flow_id,
                            "timestamp_iso": _utc_iso(o.timestamp_epoch),
                            "attack_probability": round(o.attack_probability, 6),
                        }
                        for o in win
                    ]
                    for ip, win in self._attack_windows.items()
                },
            }

    def recent_events(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock:
            return [asdict(ev) for ev in list(self._events)[:limit]]

    def stats(self) -> Dict[str, Any]:
        now = self._time_fn()
        with self._lock:
            self._purge_expired_locked(now)
            return {
                "blocked_flows_count": len(self._blocked_flows),
                "blocked_ips_count": len(self._blocked_ips),
                "flow_blocks_total": self.flow_blocks_total,
                "source_ip_blocks_total": self.source_ip_blocks_total,
                "duplicate_flow_classifications_total": self.duplicate_flow_classifications_total,
                "active_attack_windows": len(self._attack_windows),
                "flow_block_ttl_sec": self.flow_block_ttl_sec,
                "source_block_ttl_sec": self.source_block_ttl_sec,
                "source_block_threshold": self.source_block_threshold,
                "source_block_window_sec": self.source_block_window_sec,
                "enable_source_ip_blocking": self.enable_source_ip_blocking,
                "enable_iptables": self.enable_iptables,
                "total_audit_events": len(self._events),
            }
