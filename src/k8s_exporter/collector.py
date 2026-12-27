"""Metric parsing, counter-delta calculations, and Prometheus exposition formatting."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
import math
import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from k8s_exporter.config import ExporterConfig
from k8s_exporter.k8s_client import parse_cpu_quantity, parse_memory_quantity
from k8s_exporter.pod_selector import classify_application_pod_states, is_active_workload_pod


log = logging.getLogger("k8s-exporter")

_PROM_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)\{([^}]*)\}\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[Nn]a[Nn]|[+-]?[Ii]nf)(?:\s+(\d+))?\s*$"
)
_LABEL_PAIR_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"\\])*)"')


def _parse_iso_timestamp(raw: Optional[str]) -> Optional[float]:
    """Parse an RFC3339/ISO-8601 timestamp (including trailing 'Z') into epoch seconds."""
    if not raw:
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _escape_label_value(val: str) -> str:
    return val.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _parse_labels(raw_labels: str) -> Dict[str, str]:
    labels: Dict[str, str] = {}
    for key, val in _LABEL_PAIR_RE.findall(raw_labels):
        labels[key] = val.replace('\\"', '"').replace("\\n", "\n").replace("\\\\", "\\")
    return labels


@dataclass
class ResourceMetricSample:
    """Single parsed sample from kubelet /metrics/resource."""

    value: float
    timestamp_sec: Optional[float]


def parse_metrics_resource(text: str) -> Dict[Tuple[str, str, str], Dict[str, ResourceMetricSample]]:
    """Parse kubelet /metrics/resource Prometheus text into per-container metric dicts.

    Returns mapping: (namespace, pod, container) -> {metric_name: ResourceMetricSample}.
    """
    target_metrics = {
        "container_cpu_usage_seconds_total",
        "container_memory_working_set_bytes",
        "container_start_time_seconds",
    }
    parsed: Dict[Tuple[str, str, str], Dict[str, ResourceMetricSample]] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = _PROM_LINE_RE.match(line)
        if not match:
            continue
        metric_name, raw_labels, raw_val, raw_ts_ms = match.groups()
        if metric_name not in target_metrics:
            continue
        labels = _parse_labels(raw_labels)
        ns = labels.get("namespace", "")
        pod = labels.get("pod", "")
        ctr = labels.get("container", "")
        if not ns or not pod or not ctr or ctr == "POD":
            continue
        try:
            val = float(raw_val)
        except ValueError:
            continue
        if not math.isfinite(val) or val < 0.0:
            continue
        ts_sec = float(raw_ts_ms) / 1000.0 if raw_ts_ms is not None else None
        key = (ns, pod, ctr)
        parsed.setdefault(key, {})[metric_name] = ResourceMetricSample(value=val, timestamp_sec=ts_sec)
    return parsed


def parse_metrics_cadvisor(
    text: str,
) -> Dict[Tuple[str, str, str], Dict[str, Dict[str, ResourceMetricSample]]]:
    """Parse kubelet /metrics/cadvisor disk read/write byte counters per container and device.

    Returns mapping: (namespace, pod, container) -> {metric_name -> {device -> ResourceMetricSample}}.
    """
    target_metrics = {
        "container_fs_reads_bytes_total",
        "container_fs_writes_bytes_total",
    }
    parsed: Dict[Tuple[str, str, str], Dict[str, Dict[str, ResourceMetricSample]]] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = _PROM_LINE_RE.match(line)
        if not match:
            continue
        metric_name, raw_labels, raw_val, raw_ts_ms = match.groups()
        if metric_name not in target_metrics:
            continue
        labels = _parse_labels(raw_labels)
        ns = labels.get("namespace", "")
        pod = labels.get("pod", "")
        ctr = labels.get("container", "")
        device = labels.get("device", "default") or "default"
        if not ns or not pod or not ctr or ctr == "POD":
            continue
        try:
            val = float(raw_val)
        except ValueError:
            continue
        if not math.isfinite(val) or val < 0.0:
            continue
        ts_sec = float(raw_ts_ms) / 1000.0 if raw_ts_ms is not None else None
        key = (ns, pod, ctr)
        parsed.setdefault(key, {}).setdefault(metric_name, {})[device] = ResourceMetricSample(
            value=val,
            timestamp_sec=ts_sec,
        )
    return parsed


@dataclass
class SummaryContainerStats:
    """Container metrics parsed from kubelet /stats/summary."""

    cpu_core_seconds: Optional[float]
    cpu_time_sec: Optional[float]
    memory_working_set_bytes: Optional[float]
    start_time_sec: Optional[float]


@dataclass
class SummaryPodStats:
    """Pod and nested container metrics parsed from kubelet /stats/summary."""

    uid: str
    namespace: str
    pod: str
    net_rx_bytes: Optional[float]
    net_tx_bytes: Optional[float]
    net_time_sec: Optional[float]
    containers: Dict[str, SummaryContainerStats] = field(default_factory=dict)


def parse_stats_summary(payload: Dict[str, Any]) -> Dict[Tuple[str, str], SummaryPodStats]:
    """Parse kubelet /stats/summary JSON into mapping: (namespace, pod) -> SummaryPodStats."""
    pods_map: Dict[Tuple[str, str], SummaryPodStats] = {}
    for pod_entry in payload.get("pods", []):
        pod_ref = pod_entry.get("podRef", {})
        ns = str(pod_ref.get("namespace", ""))
        pod = str(pod_ref.get("name", ""))
        uid = str(pod_ref.get("uid", "")) or f"{ns}/{pod}"
        if not ns or not pod:
            continue

        net = pod_entry.get("network") or {}
        rx_bytes = net.get("rxBytes")
        tx_bytes = net.get("txBytes")
        if (rx_bytes is None or tx_bytes is None) and net.get("interfaces"):
            iface = net["interfaces"][0]
            if rx_bytes is None:
                rx_bytes = iface.get("rxBytes")
            if tx_bytes is None:
                tx_bytes = iface.get("txBytes")

        net_rx = float(rx_bytes) if rx_bytes is not None and float(rx_bytes) >= 0.0 else None
        net_tx = float(tx_bytes) if tx_bytes is not None and float(tx_bytes) >= 0.0 else None
        net_ts = _parse_iso_timestamp(net.get("time"))

        containers: Dict[str, SummaryContainerStats] = {}
        for ctr_entry in pod_entry.get("containers", []):
            cname = str(ctr_entry.get("name", ""))
            if not cname or cname == "POD":
                continue
            cpu_info = ctr_entry.get("cpu") or {}
            mem_info = ctr_entry.get("memory") or {}
            raw_nano = cpu_info.get("usageCoreNanoSeconds")
            cpu_sec = float(raw_nano) / 1e9 if raw_nano is not None and float(raw_nano) >= 0.0 else None
            cpu_ts = _parse_iso_timestamp(cpu_info.get("time"))
            ws_bytes = mem_info.get("workingSetBytes")
            mem_ws = float(ws_bytes) if ws_bytes is not None and float(ws_bytes) >= 0.0 else None
            start_ts = _parse_iso_timestamp(ctr_entry.get("startTime"))
            containers[cname] = SummaryContainerStats(
                cpu_core_seconds=cpu_sec,
                cpu_time_sec=cpu_ts,
                memory_working_set_bytes=mem_ws,
                start_time_sec=start_ts,
            )

        pods_map[(ns, pod)] = SummaryPodStats(
            uid=uid,
            namespace=ns,
            pod=pod,
            net_rx_bytes=net_rx,
            net_tx_bytes=net_tx,
            net_time_sec=net_ts,
            containers=containers,
        )
    return pods_map


@dataclass
class ContainerResourceSpec:
    """Resolved CPU and memory denominators for one container."""

    cpu_denom_cores: Optional[float]
    mem_denom_bytes: Optional[float]


@dataclass
class PodSpecInfo:
    """Running pod metadata and container resource denominators."""

    uid: str
    namespace: str
    pod: str
    node_name: str
    containers: Dict[str, ContainerResourceSpec]


def _pick_denominator(
    primary: Optional[float],
    fallback: Optional[float],
) -> Optional[float]:
    if primary is not None and primary > 0.0:
        return primary
    if fallback is not None and fallback > 0.0:
        return fallback
    return None


def extract_pod_specs(
    pods: List[Dict[str, Any]],
    cfg: ExporterConfig,
) -> Dict[Tuple[str, str], PodSpecInfo]:
    """Extract active, ready pod specs and CPU/memory denominators from Pod API objects."""
    specs: Dict[Tuple[str, str], PodSpecInfo] = {}
    for pod_obj in pods:
        if not is_active_workload_pod(pod_obj, cfg):
            continue
        meta = pod_obj.get("metadata", {})
        spec = pod_obj.get("spec", {})

        ns = str(meta.get("namespace", ""))
        pod_name = str(meta.get("name", ""))
        uid = str(meta.get("uid", "")) or f"{ns}/{pod_name}"
        node_name = str(spec.get("nodeName", ""))

        ctr_specs: Dict[str, ContainerResourceSpec] = {}
        for c in spec.get("containers", []):
            cname = str(c.get("name", ""))
            if not cname or cname == "POD":
                continue
            res = c.get("resources") or {}
            req = res.get("requests") or {}
            lim = res.get("limits") or {}

            cpu_req = parse_cpu_quantity(req.get("cpu"))
            cpu_lim = parse_cpu_quantity(lim.get("cpu"))
            mem_req = parse_memory_quantity(req.get("memory"))
            mem_lim = parse_memory_quantity(lim.get("memory"))

            if cfg.cpu_denominator == "limits":
                cpu_denom = _pick_denominator(cpu_lim, cpu_req)
            else:
                cpu_denom = _pick_denominator(cpu_req, cpu_lim)

            if cfg.mem_denominator == "requests":
                mem_denom = _pick_denominator(mem_req, mem_lim)
            else:
                mem_denom = _pick_denominator(mem_lim, mem_req)

            ctr_specs[cname] = ContainerResourceSpec(
                cpu_denom_cores=cpu_denom,
                mem_denom_bytes=mem_denom,
            )

        if ctr_specs:
            specs[(ns, pod_name)] = PodSpecInfo(
                uid=uid,
                namespace=ns,
                pod=pod_name,
                node_name=node_name,
                containers=ctr_specs,
            )
    return specs


@dataclass
class _CpuCounterState:
    timestamp_sec: float
    value_core_sec: float
    start_time_sec: Optional[float]
    last_rate_cores: Optional[float] = None


@dataclass
class _NetCounterState:
    timestamp_sec: float
    rx_bytes: float
    tx_bytes: float
    last_in_bps: Optional[float] = None
    last_out_bps: Optional[float] = None


@dataclass
class ContainerMetricsRecord:
    """Computed metrics for one container ready for Prometheus exposition."""

    namespace: str
    pod: str
    container: str
    cpu_util_percent: Optional[float] = None
    mem_util_percent: Optional[float] = None
    net_in_bps: Optional[float] = None
    net_out_bps: Optional[float] = None
    disk_read_bytes_per_sec: Optional[float] = None
    disk_write_bytes_per_sec: Optional[float] = None


@dataclass
class ExporterSnapshot:
    """Atomic immutable snapshot served by the HTTP /metrics endpoint."""

    up: int
    scrape_errors_total: int
    scrape_duration_seconds: float
    skipped_containers_total: Dict[str, int]
    records: List[ContainerMetricsRecord]
    collected_at_epoch: float
    last_error: str = ""
    active_pods: List[Tuple[str, str, str]] = field(default_factory=list)
    app_pod_states: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class _DiskDeviceCounterState:
    timestamp_sec: float
    value_bytes: float
    start_time_sec: Optional[float]
    last_rate_bps: Optional[float] = None


class MetricsCollectorState:
    """Stateful counter-delta processor for pod CPU, memory, network, and disk I/O rates."""

    def __init__(self, cfg: ExporterConfig) -> None:
        self.cfg = cfg
        self._cpu_state: Dict[Tuple[str, str], _CpuCounterState] = {}
        self._net_state: Dict[str, _NetCounterState] = {}
        self._disk_read_state: Dict[Tuple[str, str, str], _DiskDeviceCounterState] = {}
        self._disk_write_state: Dict[Tuple[str, str, str], _DiskDeviceCounterState] = {}
        self.scrape_errors_total: int = 0
        self.skipped_containers_total: Dict[str, int] = {}
        self.last_active_pods: List[Tuple[str, str, str]] = []
        self.last_app_pod_states: List[Dict[str, Any]] = []

    def _inc_skipped(self, reason: str) -> None:
        self.skipped_containers_total[reason] = self.skipped_containers_total.get(reason, 0) + 1

    def _update_cpu_rate(
        self,
        pod_uid: str,
        container: str,
        curr_val: Optional[float],
        curr_ts: Optional[float],
        curr_start: Optional[float],
    ) -> Optional[float]:
        if curr_val is None or curr_ts is None:
            return None

        key = (pod_uid, container)
        prev = self._cpu_state.get(key)
        if prev is None:
            self._cpu_state[key] = _CpuCounterState(curr_ts, curr_val, curr_start, None)
            return None

        # Detect container restart via start_time change or cumulative counter reset
        start_changed = (
            prev.start_time_sec is not None
            and curr_start is not None
            and abs(curr_start - prev.start_time_sec) > 1.0
        )
        if start_changed or curr_val < prev.value_core_sec:
            self._cpu_state[key] = _CpuCounterState(curr_ts, curr_val, curr_start, None)
            return None

        # Stale/cached sample from kubelet: hold previous valid rate
        if curr_ts <= prev.timestamp_sec:
            return prev.last_rate_cores

        dt = curr_ts - prev.timestamp_sec
        if dt < self.cfg.min_delta_sec:
            return prev.last_rate_cores

        rate_cores = (curr_val - prev.value_core_sec) / dt
        if rate_cores < 0.0:
            self._cpu_state[key] = _CpuCounterState(curr_ts, curr_val, curr_start, None)
            return None

        self._cpu_state[key] = _CpuCounterState(curr_ts, curr_val, curr_start, rate_cores)
        return rate_cores

    def _update_net_rates(
        self,
        pod_uid: str,
        rx_curr: Optional[float],
        tx_curr: Optional[float],
        curr_ts: Optional[float],
    ) -> Tuple[Optional[float], Optional[float]]:
        if rx_curr is None or tx_curr is None or curr_ts is None:
            return None, None

        prev = self._net_state.get(pod_uid)
        if prev is None:
            self._net_state[pod_uid] = _NetCounterState(curr_ts, rx_curr, tx_curr, None, None)
            return None, None

        if rx_curr < prev.rx_bytes or tx_curr < prev.tx_bytes:
            self._net_state[pod_uid] = _NetCounterState(curr_ts, rx_curr, tx_curr, None, None)
            return None, None

        if curr_ts <= prev.timestamp_sec:
            return prev.last_in_bps, prev.last_out_bps

        dt = curr_ts - prev.timestamp_sec
        if dt < self.cfg.min_delta_sec:
            return prev.last_in_bps, prev.last_out_bps

        in_bps = (rx_curr - prev.rx_bytes) / dt
        out_bps = (tx_curr - prev.tx_bytes) / dt
        self._net_state[pod_uid] = _NetCounterState(curr_ts, rx_curr, tx_curr, in_bps, out_bps)
        return in_bps, out_bps

    def _update_disk_rate(
        self,
        state_map: Dict[Tuple[str, str, str], _DiskDeviceCounterState],
        pod_uid: str,
        container: str,
        device_samples: Optional[Dict[str, ResourceMetricSample]],
        curr_start: Optional[float],
        fallback_ts: float,
    ) -> Optional[float]:
        """Compute total bytes/sec across all block devices for one container.

        Returns None when no counter series exist for the container, or when no device
        has a valid post-baseline/post-reset delta yet. Emits 0.0 only when existing
        counters report zero increase over a valid interval.
        """
        if not device_samples:
            return None

        prefix = (pod_uid, container)
        for stale_key in [k for k in state_map if k[:2] == prefix and k[2] not in device_samples]:
            del state_map[stale_key]

        total_bps = 0.0
        has_valid_rate = False

        for device, sample in sorted(device_samples.items()):
            curr_val = sample.value
            curr_ts = sample.timestamp_sec if sample.timestamp_sec is not None else fallback_ts
            key = (pod_uid, container, device)
            prev = state_map.get(key)

            if prev is None:
                state_map[key] = _DiskDeviceCounterState(curr_ts, curr_val, curr_start, None)
                continue

            start_changed = (
                prev.start_time_sec is not None
                and curr_start is not None
                and abs(curr_start - prev.start_time_sec) > 1.0
            )
            if start_changed or curr_val < prev.value_bytes:
                state_map[key] = _DiskDeviceCounterState(curr_ts, curr_val, curr_start, None)
                continue

            if curr_ts <= prev.timestamp_sec:
                if prev.last_rate_bps is not None:
                    total_bps += prev.last_rate_bps
                    has_valid_rate = True
                continue

            dt = curr_ts - prev.timestamp_sec
            if dt < self.cfg.min_delta_sec:
                if prev.last_rate_bps is not None:
                    total_bps += prev.last_rate_bps
                    has_valid_rate = True
                continue

            rate_bps = (curr_val - prev.value_bytes) / dt
            if rate_bps < 0.0:
                state_map[key] = _DiskDeviceCounterState(curr_ts, curr_val, curr_start, None)
                continue

            state_map[key] = _DiskDeviceCounterState(curr_ts, curr_val, curr_start, rate_bps)
            total_bps += rate_bps
            has_valid_rate = True

        return total_bps if has_valid_rate else None

    def process_poll(
        self,
        pods: List[Dict[str, Any]],
        node_summaries: Dict[str, Dict[str, Any]],
        node_resource_texts: Dict[str, str],
        now_epoch: Optional[float] = None,
        node_cadvisor_texts: Optional[Dict[str, str]] = None,
    ) -> List[ContainerMetricsRecord]:
        """Compute per-container metrics from Pod API specs and per-node kubelet data."""
        fallback_ts = float(now_epoch if now_epoch is not None else time.time())
        pod_specs = extract_pod_specs(pods, self.cfg)
        self.last_app_pod_states = classify_application_pod_states(pods, self.cfg)
        self.last_active_pods = [
            (ns, pod_name, cname)
            for (ns, pod_name), pspec in sorted(pod_specs.items())
            for cname in sorted(pspec.containers.keys())
        ]

        merged_summary: Dict[Tuple[str, str], SummaryPodStats] = {}
        for payload in node_summaries.values():
            merged_summary.update(parse_stats_summary(payload))

        merged_resource: Dict[Tuple[str, str, str], Dict[str, ResourceMetricSample]] = {}
        for text in node_resource_texts.values():
            merged_resource.update(parse_metrics_resource(text))

        merged_cadvisor: Dict[Tuple[str, str, str], Dict[str, Dict[str, ResourceMetricSample]]] = {}
        for text in (node_cadvisor_texts or {}).values():
            merged_cadvisor.update(parse_metrics_cadvisor(text))

        active_uids: Set[str] = set()
        records: List[ContainerMetricsRecord] = []

        for (ns, pod_name), pspec in sorted(pod_specs.items()):
            active_uids.add(pspec.uid)
            pod_sum = merged_summary.get((ns, pod_name))

            net_ts = (
                pod_sum.net_time_sec if (pod_sum and pod_sum.net_time_sec is not None) else fallback_ts
            )
            net_in_bps, net_out_bps = self._update_net_rates(
                pod_uid=pspec.uid,
                rx_curr=pod_sum.net_rx_bytes if pod_sum else None,
                tx_curr=pod_sum.net_tx_bytes if pod_sum else None,
                curr_ts=net_ts,
            )

            for cname, cspec in sorted(pspec.containers.items()):
                res_samples = merged_resource.get((ns, pod_name, cname), {})
                sum_ctr = pod_sum.containers.get(cname) if pod_sum else None

                # CPU cumulative counter: prefer /metrics/resource, fallback to /stats/summary
                cpu_res = res_samples.get("container_cpu_usage_seconds_total")
                if cpu_res is not None:
                    cpu_val = cpu_res.value
                    cpu_ts = (
                        cpu_res.timestamp_sec
                        if cpu_res.timestamp_sec is not None
                        else (sum_ctr.cpu_time_sec if (sum_ctr and sum_ctr.cpu_time_sec is not None) else fallback_ts)
                    )
                elif sum_ctr is not None and sum_ctr.cpu_core_seconds is not None:
                    cpu_val = sum_ctr.cpu_core_seconds
                    cpu_ts = sum_ctr.cpu_time_sec if sum_ctr.cpu_time_sec is not None else fallback_ts
                else:
                    cpu_val = None
                    cpu_ts = None

                start_res = res_samples.get("container_start_time_seconds")
                start_ts = (
                    start_res.value
                    if start_res is not None
                    else (sum_ctr.start_time_sec if sum_ctr else None)
                )

                cpu_rate = self._update_cpu_rate(
                    pod_uid=pspec.uid,
                    container=cname,
                    curr_val=cpu_val,
                    curr_ts=cpu_ts,
                    curr_start=start_ts,
                )

                cpu_util_pct: Optional[float] = None
                if cspec.cpu_denom_cores is None:
                    self._inc_skipped("missing_cpu_spec")
                elif cpu_rate is not None:
                    cpu_util_pct = 100.0 * (cpu_rate / cspec.cpu_denom_cores)
                    if self.cfg.clip_cpu_percent:
                        cpu_util_pct = min(100.0, max(0.0, cpu_util_pct))

                # Memory working set: prefer /metrics/resource, fallback to /stats/summary
                mem_res = res_samples.get("container_memory_working_set_bytes")
                if mem_res is not None:
                    mem_ws = mem_res.value
                elif sum_ctr is not None and sum_ctr.memory_working_set_bytes is not None:
                    mem_ws = sum_ctr.memory_working_set_bytes
                else:
                    mem_ws = None

                mem_util_pct: Optional[float] = None
                if cspec.mem_denom_bytes is None:
                    self._inc_skipped("missing_mem_spec")
                elif mem_ws is not None:
                    mem_util_pct = 100.0 * (mem_ws / cspec.mem_denom_bytes)

                cad_samples = merged_cadvisor.get((ns, pod_name, cname), {})
                disk_read_bps = self._update_disk_rate(
                    state_map=self._disk_read_state,
                    pod_uid=pspec.uid,
                    container=cname,
                    device_samples=cad_samples.get("container_fs_reads_bytes_total"),
                    curr_start=start_ts,
                    fallback_ts=fallback_ts,
                )
                disk_write_bps = self._update_disk_rate(
                    state_map=self._disk_write_state,
                    pod_uid=pspec.uid,
                    container=cname,
                    device_samples=cad_samples.get("container_fs_writes_bytes_total"),
                    curr_start=start_ts,
                    fallback_ts=fallback_ts,
                )

                if (
                    cpu_util_pct is None
                    and mem_util_pct is None
                    and net_in_bps is None
                    and net_out_bps is None
                    and disk_read_bps is None
                    and disk_write_bps is None
                ):
                    continue

                records.append(
                    ContainerMetricsRecord(
                        namespace=ns,
                        pod=pod_name,
                        container=cname,
                        cpu_util_percent=cpu_util_pct,
                        mem_util_percent=mem_util_pct,
                        net_in_bps=net_in_bps,
                        net_out_bps=net_out_bps,
                        disk_read_bytes_per_sec=disk_read_bps,
                        disk_write_bytes_per_sec=disk_write_bps,
                    )
                )

        # Prune terminated / vanished pods from delta caches
        for key in [k for k in self._cpu_state if k[0] not in active_uids]:
            del self._cpu_state[key]
        for uid in [u for u in self._net_state if u not in active_uids]:
            del self._net_state[uid]
        for key in [k for k in self._disk_read_state if k[0] not in active_uids]:
            del self._disk_read_state[key]
        for key in [k for k in self._disk_write_state if k[0] not in active_uids]:
            del self._disk_write_state[key]

        return records

    def collect_once(self, client: Any) -> ExporterSnapshot:
        """Query Kubernetes API and kubelet endpoints once and return an atomic snapshot."""
        t0 = time.perf_counter()
        now_epoch = time.time()
        try:
            nodes = client.list_nodes()
            pods = client.list_pods()
            node_summaries: Dict[str, Dict[str, Any]] = {}
            node_resources: Dict[str, str] = {}
            node_cadvisors: Dict[str, str] = {}
            cad_fn = getattr(client, "get_node_metrics_cadvisor", None)
            for node in nodes:
                node_summaries[node] = client.get_node_stats_summary(node)
                node_resources[node] = client.get_node_metrics_resource(node)
                node_cadvisors[node] = cad_fn(node) if callable(cad_fn) else ""

            records = self.process_poll(
                pods=pods,
                node_summaries=node_summaries,
                node_resource_texts=node_resources,
                now_epoch=now_epoch,
                node_cadvisor_texts=node_cadvisors,
            )
            elapsed = time.perf_counter() - t0
            return ExporterSnapshot(
                up=1,
                scrape_errors_total=self.scrape_errors_total,
                scrape_duration_seconds=elapsed,
                skipped_containers_total=dict(self.skipped_containers_total),
                records=records,
                collected_at_epoch=now_epoch,
                last_error="",
                active_pods=list(self.last_active_pods),
                app_pod_states=list(self.last_app_pod_states),
            )
        except Exception as exc:
            self.scrape_errors_total += 1
            elapsed = time.perf_counter() - t0
            log.warning("Collection cycle failed: %s", exc)
            return ExporterSnapshot(
                up=0,
                scrape_errors_total=self.scrape_errors_total,
                scrape_duration_seconds=elapsed,
                skipped_containers_total=dict(self.skipped_containers_total),
                records=[],
                collected_at_epoch=now_epoch,
                last_error=str(exc),
            )


def format_prometheus_metrics(snapshot: ExporterSnapshot) -> str:
    """Render an ExporterSnapshot in Prometheus text exposition format v0.0.4."""
    lines: List[str] = []

    def _labels(rec: ContainerMetricsRecord) -> str:
        return (
            f'namespace="{_escape_label_value(rec.namespace)}",'
            f'pod="{_escape_label_value(rec.pod)}",'
            f'container="{_escape_label_value(rec.container)}"'
        )

    metric_specs = [
        (
            "cpu_util_percent",
            "Container CPU utilization percentage relative to CPU request (or limit fallback)",
            "gauge",
            lambda r: r.cpu_util_percent,
            4,
        ),
        (
            "mem_util_percent",
            "Container memory working set utilization percentage relative to memory limit (or request fallback)",
            "gauge",
            lambda r: r.mem_util_percent,
            4,
        ),
        (
            "net_in_bps",
            "Pod incoming network traffic in bytes/sec (tagged per application container)",
            "gauge",
            lambda r: r.net_in_bps,
            2,
        ),
        (
            "net_out_bps",
            "Pod outgoing network traffic in bytes/sec (tagged per application container)",
            "gauge",
            lambda r: r.net_out_bps,
            2,
        ),
        (
            "disk_read_bytes_per_sec",
            "Container filesystem/block read throughput in bytes/sec from kubelet cAdvisor",
            "gauge",
            lambda r: r.disk_read_bytes_per_sec,
            2,
        ),
        (
            "disk_write_bytes_per_sec",
            "Container filesystem/block write throughput in bytes/sec from kubelet cAdvisor",
            "gauge",
            lambda r: r.disk_write_bytes_per_sec,
            2,
        ),
    ]

    for name, help_text, mtype, getter, precision in metric_specs:
        lines.append(f"# HELP {name} {help_text}")
        lines.append(f"# TYPE {name} {mtype}")
        for rec in snapshot.records:
            val = getter(rec)
            if val is not None and math.isfinite(val):
                lines.append(f"{name}{{{_labels(rec)}}} {val:.{precision}f}")

    active_targets = (
        sorted(set(snapshot.active_pods))
        if snapshot.active_pods
        else sorted({(r.namespace, r.pod, r.container) for r in snapshot.records})
    )
    lines.append(
        "# HELP workload_pod_active 1 for each eligible active, ready, non-terminating workload pod container"
    )
    lines.append("# TYPE workload_pod_active gauge")
    for ns, pod, ctr in active_targets:
        lbl = (
            f'namespace="{_escape_label_value(ns)}",'
            f'pod="{_escape_label_value(pod)}",'
            f'container="{_escape_label_value(ctr)}"'
        )
        lines.append(f"workload_pod_active{{{lbl}}} 1")

    if snapshot.up == 1:
        lines.append(
            "# HELP workload_app_pod_state Readiness state (1=ready, 0=not ready) for application pods by role"
        )
        lines.append("# TYPE workload_app_pod_state gauge")
        for st in snapshot.app_pod_states:
            lbl = (
                f'namespace="{_escape_label_value(st["namespace"])}",'
                f'pod="{_escape_label_value(st["pod"])}",'
                f'role="{_escape_label_value(st["role"])}",'
                f'ready="{_escape_label_value(st["ready"])}"'
            )
            lines.append(f'workload_app_pod_state{{{lbl}}} {int(st["ready_val"])}')

        role_counts: Dict[Tuple[str, str], int] = {}
        namespaces = sorted({st["namespace"] for st in snapshot.app_pod_states})
        for ns in namespaces:
            for role_name in ("active_primary", "promoted_standby", "inactive_standby"):
                role_counts[(ns, role_name)] = 0
        for st in snapshot.app_pod_states:
            role = st["role"]
            if role in ("active_primary", "promoted_standby") and st["ready_val"] == 1:
                role_counts[(st["namespace"], role)] += 1
            elif role == "inactive_standby":
                role_counts[(st["namespace"], role)] += 1

        lines.append(
            "# HELP workload_app_role_pods Count of application pods by role (active_primary, promoted_standby, inactive_standby)"
        )
        lines.append("# TYPE workload_app_role_pods gauge")
        for (ns, role_name), cnt in sorted(role_counts.items()):
            lines.append(
                f'workload_app_role_pods{{namespace="{_escape_label_value(ns)}",role="{_escape_label_value(role_name)}"}} {cnt}'
            )

    lines.append("# HELP k8s_exporter_up 1 if the latest Kubernetes/kubelet metric collection succeeded, 0 otherwise")
    lines.append("# TYPE k8s_exporter_up gauge")
    lines.append(f"k8s_exporter_up {snapshot.up}")

    lines.append("# HELP k8s_exporter_scrape_errors_total Total number of failed exporter collection cycles")
    lines.append("# TYPE k8s_exporter_scrape_errors_total counter")
    lines.append(f"k8s_exporter_scrape_errors_total {snapshot.scrape_errors_total}")

    lines.append("# HELP k8s_exporter_scrape_duration_seconds Duration of the last background collection cycle in seconds")
    lines.append("# TYPE k8s_exporter_scrape_duration_seconds gauge")
    lines.append(f"k8s_exporter_scrape_duration_seconds {snapshot.scrape_duration_seconds:.6f}")

    if snapshot.skipped_containers_total:
        lines.append("# HELP k8s_exporter_skipped_containers_total Total container metric evaluations skipped due to missing resource specs")
        lines.append("# TYPE k8s_exporter_skipped_containers_total counter")
        for reason, count in sorted(snapshot.skipped_containers_total.items()):
            lines.append(
                f'k8s_exporter_skipped_containers_total{{reason="{_escape_label_value(reason)}"}} {count}'
            )

    return "\n".join(lines) + "\n"
