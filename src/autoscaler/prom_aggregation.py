"""Shared multi-pod Prometheus query builders, raw timestamp-based deduplication, and validation.

Used identically by both `src/collect_k8s_workload_15m.py` and `src/autoscaler/prom_window_fetcher.py`
(and `experiment_runner.py`) so offline collection, readiness probing, and live autoscaling
always compute identical per-replica-scale 15-minute observations.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from src.autoscaler.config import FEATURES_6


PodKey = Tuple[str, str, str]  # (namespace, pod, container)
PromQueryFn = Callable[[str, Dict[str, str]], Dict[str, Any]]
_STALE_TEXT_MARKERS = {"stale", "stalenan"}


class WindowValidationError(ValueError):
    """Raised when Prometheus or NPZ telemetry fails completeness, finiteness, or continuity gates."""


@dataclass(frozen=True)
class RawMetricSample:
    """Single raw observation returned by a Prometheus range-vector query."""

    instance: str
    timestamp_sec: float
    value: float


@dataclass(frozen=True)
class DeduplicatedObservation:
    """Single cross-instance deduplicated observation contributing 1 unit of coverage."""

    timestamp_sec: float
    value: float
    instances: Tuple[str, ...]
    raw_count: int


@dataclass(frozen=True)
class AggregatedBinResult:
    """Validated 15-minute multi-pod observation for a single aligned timestamp."""

    timestamp: int
    feature_values: Dict[str, float]
    min_scrape_counts_per_feature: Dict[str, int]
    min_scrape_count_15m: int
    active_pods: Tuple[str, ...]
    included_pods: Tuple[str, ...]
    excluded_pods: Tuple[str, ...]
    per_pod_feature_means: Dict[str, Dict[str, float]]
    per_pod_scrape_counts: Dict[str, Dict[str, int]]


def interval_to_promql_window(interval_sec: int) -> str:
    """Format an interval in seconds as a PromQL range duration."""
    if interval_sec % 60 == 0 and interval_sec >= 60:
        return f"{interval_sec // 60}m"
    return f"{int(interval_sec)}s"


def build_prom_selector(
    namespace: str,
    container: str,
    pod_regex: Optional[str] = None,
) -> str:
    """Build PromQL label selector without hardcoded pod names or exporter instances."""
    parts = [f'namespace="{namespace}"', f'container="{container}"']
    if pod_regex:
        parts.append(f'pod=~"{pod_regex}"')
    return ",".join(parts)


def build_inventory_promql(
    active_pod_metric: str,
    selector: str,
    window_str: Optional[str] = None,
) -> str:
    """Query currently active eligible pods at the observation timestamp (respects staleness)."""
    _ = window_str  # Unused intentionally: never use 15m max_over_time for current inventory.
    return f"max by (namespace, pod, container) ({active_pod_metric}{{{selector}}})"


def build_feature_range_vector_promql(
    feature: str,
    selector: str,
    window_str: str = "15m",
) -> str:
    """Build a raw range-vector selector preserving exact observation timestamps and `instance` labels."""
    return f"{feature}{{{selector}}}[{window_str}]"


def _parse_prom_float(raw_val: Any) -> float:
    try:
        return float(raw_val)
    except (TypeError, ValueError):
        return float("nan")


def _extract_pod_key(
    metric: Dict[str, Any],
    default_namespace: str,
    default_container: str,
    query_desc: str,
) -> PodKey:
    ns = str(metric.get("namespace") or default_namespace)
    pod = str(metric.get("pod") or "")
    ctr = str(metric.get("container") or default_container)
    if not pod:
        raise WindowValidationError(
            f"Prometheus series missing 'pod' label for {query_desc}: {metric}"
        )
    return (ns, pod, ctr)


def _validate_prom_payload(payload: Dict[str, Any], query_desc: str) -> List[Dict[str, Any]]:
    if not isinstance(payload, dict) or payload.get("status") != "success":
        raise WindowValidationError(f"Prometheus query error for {query_desc}: {payload}")
    data = payload.get("data")
    if not isinstance(data, dict) or not isinstance(data.get("result"), list):
        raise WindowValidationError(f"Malformed Prometheus response data for {query_desc}: {payload}")
    return data["result"]


def parse_instant_pod_series(
    payload: Dict[str, Any],
    default_namespace: str,
    default_container: str,
    query_desc: str,
) -> Dict[PodKey, float]:
    """Parse `/api/v1/query` vector result into `(namespace, pod, container) -> float`."""
    results = _validate_prom_payload(payload, query_desc)
    out: Dict[PodKey, float] = {}
    for series in results:
        if not isinstance(series, dict):
            raise WindowValidationError(f"Malformed series entry in {query_desc}: {series}")
        metric = series.get("metric") or {}
        pkey = _extract_pod_key(metric, default_namespace, default_container, query_desc)
        if pkey in out:
            raise WindowValidationError(
                f"Duplicate Prometheus series for pod {pkey} in {query_desc}"
            )
        val_pair = series.get("value")
        if not isinstance(val_pair, (list, tuple)) or len(val_pair) < 2:
            raise WindowValidationError(
                f"Malformed Prometheus instant value for {pkey} in {query_desc}: {val_pair}"
            )
        out[pkey] = _parse_prom_float(val_pair[1])
    return out


def parse_range_pod_series(
    payload: Dict[str, Any],
    default_namespace: str,
    default_container: str,
    query_desc: str,
) -> Dict[int, Dict[PodKey, float]]:
    """Parse `/api/v1/query_range` matrix result into `ts -> {(namespace, pod, container) -> float}`."""
    results = _validate_prom_payload(payload, query_desc)
    out: Dict[int, Dict[PodKey, float]] = {}
    for series in results:
        if not isinstance(series, dict):
            raise WindowValidationError(f"Malformed matrix series entry in {query_desc}: {series}")
        metric = series.get("metric") or {}
        pkey = _extract_pod_key(metric, default_namespace, default_container, query_desc)
        values = series.get("values")
        if not isinstance(values, list):
            raise WindowValidationError(f"Malformed values list for {pkey} in {query_desc}")
        for pair in values:
            if not isinstance(pair, (list, tuple)) or len(pair) < 2:
                raise WindowValidationError(f"Malformed value pair for {pkey} in {query_desc}: {pair}")
            ts_val = _parse_prom_float(pair[0])
            if not math.isfinite(ts_val):
                raise WindowValidationError(f"Non-finite timestamp for {pkey} in {query_desc}: {pair[0]}")
            ts = int(ts_val)
            ts_map = out.setdefault(ts, {})
            if pkey in ts_map:
                raise WindowValidationError(
                    f"Duplicate Prometheus series for pod {pkey} at ts={ts} in {query_desc}"
                )
            ts_map[pkey] = _parse_prom_float(pair[1])
    return out


def parse_range_vector_samples(
    payload: Dict[str, Any],
    default_namespace: str,
    default_container: str,
    query_desc: str,
) -> Dict[PodKey, List[RawMetricSample]]:
    """Parse `/api/v1/query` matrix (`metric[window]`) into per-pod raw samples preserving `instance`."""
    results = _validate_prom_payload(payload, query_desc)
    out: Dict[PodKey, List[RawMetricSample]] = {}
    seen_series: Set[Tuple[PodKey, str]] = set()

    for series in results:
        if not isinstance(series, dict):
            raise WindowValidationError(f"Malformed range-vector series in {query_desc}: {series}")
        metric = series.get("metric")
        if not isinstance(metric, dict):
            raise WindowValidationError(f"Missing metric labels in {query_desc}: {series}")
        pkey = _extract_pod_key(metric, default_namespace, default_container, query_desc)
        instance = str(metric.get("instance") or "").strip()
        if not instance:
            raise WindowValidationError(
                f"Prometheus series missing 'instance' label for {pkey} in {query_desc}: {metric}"
            )
        series_id = (pkey, instance)
        if series_id in seen_series:
            raise WindowValidationError(
                f"Duplicate Prometheus series for {pkey} instance={instance} in {query_desc}"
            )
        seen_series.add(series_id)

        values = series.get("values")
        if not isinstance(values, list):
            raise WindowValidationError(
                f"Malformed values list for {pkey} instance={instance} in {query_desc}"
            )

        pod_samples = out.setdefault(pkey, [])
        for pair in values:
            if not isinstance(pair, (list, tuple)) or len(pair) < 2:
                raise WindowValidationError(
                    f"Malformed sample pair for {pkey} instance={instance} in {query_desc}: {pair}"
                )
            raw_val = pair[1]
            if isinstance(raw_val, str) and raw_val.strip().lower() in _STALE_TEXT_MARKERS:
                continue

            ts = _parse_prom_float(pair[0])
            val = _parse_prom_float(raw_val)
            if not math.isfinite(ts):
                raise WindowValidationError(
                    f"Non-finite sample timestamp for {pkey} instance={instance} in {query_desc}: {pair[0]}"
                )
            if not math.isfinite(val):
                raise WindowValidationError(
                    f"Non-finite sample value ({raw_val}) for {pkey} instance={instance} at ts={ts} in {query_desc}"
                )
            pod_samples.append(RawMetricSample(instance=instance, timestamp_sec=ts, value=val))

    return out


def deduplicate_pod_samples(
    samples: Sequence[RawMetricSample],
    max_span_sec: float = 7.5,
) -> List[DeduplicatedObservation]:
    """Deduplicate simultaneous observations across different exporter instances.

    Rules:
    - Same-instance observations are never merged (preserving jittered scrapes and
      rejecting duplicate timestamps on the same instance).
    - Across distinct instances, observations are grouped only while `ts - group_min_ts <= max_span_sec`,
      preventing transitive chaining across spans exceeding `max_span_sec` (7.5s).
    - Each group's value is the arithmetic mean of its simultaneous observations and
      contributes exactly 1 to scrape coverage and temporal averaging.
    """
    if max_span_sec < 0.0 or not math.isfinite(max_span_sec):
        raise ValueError(f"max_span_sec must be non-negative and finite, got {max_span_sec}")
    if not samples:
        return []

    seen_inst_ts: Set[Tuple[str, float]] = set()
    validated: List[RawMetricSample] = []
    for s in samples:
        if not s.instance:
            raise WindowValidationError("Sample missing exporter instance identifier")
        if not math.isfinite(s.timestamp_sec) or not math.isfinite(s.value):
            raise WindowValidationError(
                f"Non-finite sample for instance={s.instance}: ts={s.timestamp_sec}, val={s.value}"
            )
        inst_ts = (s.instance, s.timestamp_sec)
        if inst_ts in seen_inst_ts:
            raise WindowValidationError(
                f"Duplicate observation at exact timestamp ts={s.timestamp_sec} on instance={s.instance}"
            )
        seen_inst_ts.add(inst_ts)
        validated.append(s)

    validated.sort(key=lambda s: (s.timestamp_sec, s.instance))

    groups: List[List[RawMetricSample]] = []
    for sample in validated:
        if not groups:
            groups.append([sample])
            continue

        cur_group = groups[-1]
        group_min_ts = cur_group[0].timestamp_sec
        group_instances = {item.instance for item in cur_group}

        if (
            sample.instance not in group_instances
            and (sample.timestamp_sec - group_min_ts) <= max_span_sec
        ):
            cur_group.append(sample)
        else:
            groups.append([sample])

    dedup: List[DeduplicatedObservation] = []
    for grp in groups:
        cnt = len(grp)
        dedup.append(
            DeduplicatedObservation(
                timestamp_sec=sum(s.timestamp_sec for s in grp) / float(cnt),
                value=sum(s.value for s in grp) / float(cnt),
                instances=tuple(s.instance for s in grp),
                raw_count=cnt,
            )
        )
    return dedup


def partition_samples_half_open(
    samples: Sequence[RawMetricSample],
    bin_end_ts: int,
    interval_sec: int = 900,
) -> List[RawMetricSample]:
    """Filter raw observations to the strict half-open bin `(bin_end_ts - interval_sec, bin_end_ts]`."""
    bin_start = float(bin_end_ts - interval_sec)
    bin_end = float(bin_end_ts)
    return [s for s in samples if bin_start < s.timestamp_sec <= bin_end]


def aggregate_bin_from_samples(
    eval_ts: int,
    inventory_by_pod: Dict[PodKey, float],
    raw_samples_by_feature: Dict[str, Dict[PodKey, List[RawMetricSample]]],
    interval_sec: int = 900,
    scrape_interval_sec: int = 15,
    features: Sequence[str] = FEATURES_6,
    min_scrapes_per_bin: int = 50,
    allow_incomplete_pod_exclusion: bool = False,
) -> AggregatedBinResult:
    """Validate inventory, partition `(eval_ts - 900, eval_ts]`, deduplicate across instances,
    enforce per-pod scrape coverage, and compute equal-weight arithmetic mean across active pods.
    """
    for pkey, inv_val in inventory_by_pod.items():
        if not math.isfinite(inv_val):
            raise WindowValidationError(
                f"Non-finite active-pod inventory value ({inv_val}) for {pkey} at ts={eval_ts}"
            )

    active_keys = sorted(pkey for pkey, val in inventory_by_pod.items() if val >= 1.0)
    if not active_keys:
        raise WindowValidationError(
            f"Missing active-pod inventory at ts={eval_ts}: no pods currently active (=1)"
        )

    max_span_sec = float(scrape_interval_sec) / 2.0
    valid_pods: List[PodKey] = []
    excluded_pods: List[str] = []
    per_pod_means: Dict[PodKey, Dict[str, float]] = {}
    per_pod_counts: Dict[PodKey, Dict[str, int]] = {}

    for pkey in active_keys:
        pod_err: Optional[str] = None
        p_means: Dict[str, float] = {}
        p_counts: Dict[str, int] = {}

        for feat in features:
            raw_for_pod = (raw_samples_by_feature.get(feat) or {}).get(pkey)
            if not raw_for_pod:
                pod_err = f"Missing {feat} observations for active pod {pkey[1]} at ts={eval_ts}"
                break

            bin_samples = partition_samples_half_open(raw_for_pod, bin_end_ts=eval_ts, interval_sec=interval_sec)
            if not bin_samples:
                pod_err = f"No {feat} observations in ({eval_ts - interval_sec}, {eval_ts}] for pod {pkey[1]}"
                break

            dedup_obs = deduplicate_pod_samples(bin_samples, max_span_sec=max_span_sec)
            obs_count = len(dedup_obs)
            if obs_count < min_scrapes_per_bin:
                pod_err = (
                    f"Incomplete 15m scrape coverage for {feat} on pod {pkey[1]} at ts={eval_ts}: "
                    f"{obs_count} unique scrapes < required {min_scrapes_per_bin}"
                )
                break

            mean_val = sum(obs.value for obs in dedup_obs) / float(obs_count)
            if not math.isfinite(mean_val) or mean_val < 0.0:
                pod_err = f"Invalid {feat} temporal mean ({mean_val}) for pod {pkey[1]} at ts={eval_ts}"
                break
            if feat in ("cpu_util_percent", "mem_util_percent") and mean_val > 100.0:
                pod_err = (
                    f"Percentage feature {feat} exceeds 100% ({mean_val:.4f}) "
                    f"for pod {pkey[1]} at ts={eval_ts}"
                )
                break

            p_means[feat] = float(mean_val)
            p_counts[feat] = obs_count

        if pod_err is not None:
            if not allow_incomplete_pod_exclusion:
                raise WindowValidationError(pod_err)
            excluded_pods.append(pkey[1])
            continue

        valid_pods.append(pkey)
        per_pod_means[pkey] = p_means
        per_pod_counts[pkey] = p_counts

    if not valid_pods:
        raise WindowValidationError(
            f"No complete active pods remained after validation at ts={eval_ts}"
        )

    n_valid = float(len(valid_pods))
    feature_values = {
        feat: sum(per_pod_means[p][feat] for p in valid_pods) / n_valid
        for feat in features
    }
    min_counts = {
        feat: min(per_pod_counts[p][feat] for p in valid_pods)
        for feat in features
    }

    return AggregatedBinResult(
        timestamp=int(eval_ts),
        feature_values=feature_values,
        min_scrape_counts_per_feature=min_counts,
        min_scrape_count_15m=min(min_counts.values()),
        active_pods=tuple(p[1] for p in active_keys),
        included_pods=tuple(p[1] for p in valid_pods),
        excluded_pods=tuple(excluded_pods),
        per_pod_feature_means={p[1]: per_pod_means[p] for p in valid_pods},
        per_pod_scrape_counts={p[1]: per_pod_counts[p] for p in valid_pods},
    )


def fetch_and_aggregate_single_bin(
    query_fn: PromQueryFn,
    eval_ts: int,
    namespace: str,
    container: str,
    active_pod_metric: str = "workload_pod_active",
    pod_regex: Optional[str] = None,
    interval_sec: int = 900,
    scrape_interval_sec: int = 15,
    features: Sequence[str] = FEATURES_6,
    min_scrapes_per_bin: int = 50,
    allow_incomplete_pod_exclusion: bool = False,
) -> AggregatedBinResult:
    """Query Prometheus raw `[15m]` range vectors at `eval_ts` and aggregate all active pods."""
    win = interval_to_promql_window(interval_sec)
    sel = build_prom_selector(namespace=namespace, container=container, pod_regex=pod_regex)

    inv_payload = query_fn(
        "query",
        {"query": build_inventory_promql(active_pod_metric, sel), "time": str(eval_ts)},
    )
    inv_by_pod = parse_instant_pod_series(inv_payload, namespace, container, active_pod_metric)

    raw_by_feat: Dict[str, Dict[PodKey, List[RawMetricSample]]] = {}
    for feat in features:
        payload = query_fn(
            "query",
            {"query": build_feature_range_vector_promql(feat, sel, win), "time": str(eval_ts)},
        )
        raw_by_feat[feat] = parse_range_vector_samples(payload, namespace, container, f"range_vec:{feat}")

    return aggregate_bin_from_samples(
        eval_ts=eval_ts,
        inventory_by_pod=inv_by_pod,
        raw_samples_by_feature=raw_by_feat,
        interval_sec=interval_sec,
        scrape_interval_sec=scrape_interval_sec,
        features=features,
        min_scrapes_per_bin=min_scrapes_per_bin,
        allow_incomplete_pod_exclusion=allow_incomplete_pod_exclusion,
    )


def _is_uniform_grid(timestamps: Sequence[int], interval_sec: int) -> bool:
    if len(timestamps) <= 1:
        return True
    return all(int(timestamps[i + 1]) - int(timestamps[i]) == interval_sec for i in range(len(timestamps) - 1))


def fetch_and_aggregate_range(
    query_fn: PromQueryFn,
    timestamps: Sequence[int],
    namespace: str,
    container: str,
    active_pod_metric: str = "workload_pod_active",
    pod_regex: Optional[str] = None,
    interval_sec: int = 900,
    scrape_interval_sec: int = 15,
    features: Sequence[str] = FEATURES_6,
    min_scrapes_per_bin: int = 50,
    allow_incomplete_pod_exclusion: bool = False,
) -> List[AggregatedBinResult]:
    """Query Prometheus across `timestamps` using raw range vectors and aggregate each bin."""
    if not timestamps:
        raise WindowValidationError("timestamps must be non-empty")

    start_ts = int(timestamps[0])
    end_ts = int(timestamps[-1])
    sel = build_prom_selector(namespace=namespace, container=container, pod_regex=pod_regex)

    inv_payload = query_fn(
        "query_range",
        {
            "query": build_inventory_promql(active_pod_metric, sel),
            "start": str(start_ts),
            "end": str(end_ts),
            "step": str(interval_sec),
        },
    )
    inv_by_ts = parse_range_pod_series(inv_payload, namespace, container, active_pod_metric)

    if _is_uniform_grid(timestamps, interval_sec):
        total_win = interval_to_promql_window(len(timestamps) * interval_sec)
        raw_by_feat: Dict[str, Dict[PodKey, List[RawMetricSample]]] = {}
        for feat in features:
            payload = query_fn(
                "query",
                {"query": build_feature_range_vector_promql(feat, sel, total_win), "time": str(end_ts)},
            )
            raw_by_feat[feat] = parse_range_vector_samples(payload, namespace, container, f"range_vec:{feat}")

        return [
            aggregate_bin_from_samples(
                eval_ts=int(ts),
                inventory_by_pod=inv_by_ts.get(int(ts), {}),
                raw_samples_by_feature=raw_by_feat,
                interval_sec=interval_sec,
                scrape_interval_sec=scrape_interval_sec,
                features=features,
                min_scrapes_per_bin=min_scrapes_per_bin,
                allow_incomplete_pod_exclusion=allow_incomplete_pod_exclusion,
            )
            for ts in timestamps
        ]

    win = interval_to_promql_window(interval_sec)
    bins: List[AggregatedBinResult] = []
    for ts in timestamps:
        ts_int = int(ts)
        raw_by_feat_ts: Dict[str, Dict[PodKey, List[RawMetricSample]]] = {}
        for feat in features:
            payload = query_fn(
                "query",
                {"query": build_feature_range_vector_promql(feat, sel, win), "time": str(ts_int)},
            )
            raw_by_feat_ts[feat] = parse_range_vector_samples(payload, namespace, container, f"range_vec:{feat}")
        bins.append(
            aggregate_bin_from_samples(
                eval_ts=ts_int,
                inventory_by_pod=inv_by_ts.get(ts_int, {}),
                raw_samples_by_feature=raw_by_feat_ts,
                interval_sec=interval_sec,
                scrape_interval_sec=scrape_interval_sec,
                features=features,
                min_scrapes_per_bin=min_scrapes_per_bin,
                allow_incomplete_pod_exclusion=allow_incomplete_pod_exclusion,
            )
        )
    return bins
