"""Prometheus 10-step (15-minute) observation window fetcher with strict validation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import urllib.parse
import urllib.request

import numpy as np

from src.autoscaler.config import FEATURES_6, PrometheusConfig
from src.autoscaler.prom_aggregation import (
    AggregatedBinResult,
    WindowValidationError,
    fetch_and_aggregate_range,
    fetch_and_aggregate_single_bin,
)


@dataclass(frozen=True)
class TelemetryWindow:
    """Validated (1, 10, 6) telemetry window ready for forecasting."""

    X: np.ndarray
    timestamps: np.ndarray
    features: Tuple_str_type
    namespace: str
    deployment_name: str
    container: str
    scrape_counts_per_step: List[Dict[str, int]]
    source: str

    @property
    def window_start_iso(self) -> str:
        return datetime.fromtimestamp(int(self.timestamps[0]), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    @property
    def window_end_iso(self) -> str:
        return datetime.fromtimestamp(int(self.timestamps[-1]), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    @property
    def last_observed_cpu_util_percent(self) -> float:
        return float(self.X[0, -1, 0])


Tuple_str_type = tuple


def validate_telemetry_window(
    X: np.ndarray,
    timestamps: np.ndarray,
    features: Sequence[str],
    expected_features: Sequence[str] = FEATURES_6,
    seq_length: int = 10,
    interval_sec: int = 900,
    scrape_counts_per_step: Optional[List[Dict[str, int]]] = None,
    min_scrapes_per_bin: Optional[int] = None,
) -> None:
    """Enforce strict shape, feature-order, finiteness, range, continuity, and completeness checks."""
    expected_shape = (1, seq_length, len(expected_features))
    if tuple(X.shape) != expected_shape:
        raise WindowValidationError(f"Invalid window shape {tuple(X.shape)}; expected {expected_shape}")

    if list(features) != list(expected_features):
        raise WindowValidationError(f"Feature order mismatch: {list(features)} != {list(expected_features)}")

    if not np.isfinite(X).all():
        raise WindowValidationError("Input window contains NaN or Inf values")

    if (X < 0.0).any():
        raise WindowValidationError("Input window contains negative feature values")

    cpu_col = X[0, :, 0]
    mem_col = X[0, :, 1]
    if (cpu_col > 100.0).any() or (mem_col > 100.0).any():
        raise WindowValidationError("Percentage features (cpu_util_percent / mem_util_percent) exceed 100%")

    if len(timestamps) != seq_length:
        raise WindowValidationError(f"Expected {seq_length} timestamps, got {len(timestamps)}")

    ts_arr = np.asarray(timestamps, dtype=np.int64)
    diffs = np.diff(ts_arr)
    if not (diffs == interval_sec).all():
        raise WindowValidationError(
            f"Non-contiguous timestamps: expected uniform {interval_sec}s diffs, got {diffs.tolist()}"
        )

    if scrape_counts_per_step is not None and min_scrapes_per_bin is not None:
        if len(scrape_counts_per_step) != seq_length:
            raise WindowValidationError(
                f"Expected scrape counts for {seq_length} steps, got {len(scrape_counts_per_step)}"
            )
        for step_idx, cnt_map in enumerate(scrape_counts_per_step):
            for feat in expected_features:
                cnt = cnt_map.get(feat, 0)
                if cnt < min_scrapes_per_bin:
                    raise WindowValidationError(
                        f"Incomplete 15m bin at step={step_idx} ({feat}): {cnt} scrapes < required {min_scrapes_per_bin}"
                    )


def load_verified_npz_window(
    npz_path: Path,
    namespace: str = "lstm-experiments",
    deployment_name: str = "workload-primary",
    container: str = "workload-engine",
    expected_features: Sequence[str] = FEATURES_6,
    seq_length: int = 10,
    interval_sec: int = 900,
) -> TelemetryWindow:
    """Load and validate an existing L=10 NPZ window (e.g., for offline dry-run replay)."""
    npz = np.load(npz_path, allow_pickle=False)
    for key in ("X", "timestamps", "features"):
        if key not in npz:
            raise WindowValidationError(f"Missing required NPZ key '{key}' in {npz_path}")

    X = npz["X"].astype(np.float32)
    timestamps = npz["timestamps"].astype(np.int64)
    features = tuple(str(f) for f in npz["features"].tolist())

    validate_telemetry_window(
        X=X,
        timestamps=timestamps,
        features=features,
        expected_features=expected_features,
        seq_length=seq_length,
        interval_sec=interval_sec,
    )
    return TelemetryWindow(
        X=X,
        timestamps=timestamps,
        features=features,
        namespace=namespace,
        deployment_name=deployment_name,
        container=container,
        scrape_counts_per_step=[],
        source=f"npz:{npz_path}",
    )


class PromWindowFetcher:
    """Fetches the latest 10 consecutive 15-minute observations for a workload from Prometheus."""

    def __init__(
        self,
        cfg: PrometheusConfig,
        query_fn: Optional[Callable[[str, Dict[str, str]], Dict[str, Any]]] = None,
    ) -> None:
        self.cfg = cfg
        self._query_fn = query_fn or self._default_prom_get

    def _default_prom_get(self, endpoint: str, params: Dict[str, str]) -> Dict[str, Any]:
        qs = urllib.parse.urlencode(params)
        if self.cfg.prometheus_url:
            base = self.cfg.prometheus_url.rstrip("/")
            url = f"{base}/api/v1/{endpoint}?{qs}"
            with urllib.request.urlopen(url, timeout=self.cfg.request_timeout_sec) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        else:
            raw = subprocess.check_output(
                [
                    "kubectl",
                    "get",
                    "--raw",
                    f"/api/v1/namespaces/{self.cfg.kubectl_prom_service}/proxy/api/v1/{endpoint}?{qs}",
                ],
                text=True,
                timeout=self.cfg.request_timeout_sec,
            )
            payload = json.loads(raw)

        if payload.get("status") != "success":
            raise WindowValidationError(f"Prometheus API error on {endpoint}: {payload}")
        return payload

    def fetch_single_bin(self, eval_ts: int) -> AggregatedBinResult:
        """Fetch and validate a single 15-minute multi-pod observation at `eval_ts`."""
        return fetch_and_aggregate_single_bin(
            query_fn=self._query_fn,
            eval_ts=int(eval_ts),
            namespace=self.cfg.namespace,
            container=self.cfg.container,
            active_pod_metric=self.cfg.active_pod_metric,
            pod_regex=self.cfg.pod_regex,
            interval_sec=self.cfg.interval_sec,
            scrape_interval_sec=self.cfg.scrape_interval_sec,
            features=FEATURES_6,
            min_scrapes_per_bin=self.cfg.min_scrapes_per_bin,
            allow_incomplete_pod_exclusion=self.cfg.allow_incomplete_pod_exclusion,
        )

    def build_window_from_bins(
        self,
        bins: Sequence[AggregatedBinResult],
        source: str,
    ) -> TelemetryWindow:
        """Assemble and validate a (1, 10, 6) TelemetryWindow from 10 ordered bins."""
        if len(bins) != self.cfg.seq_length:
            raise WindowValidationError(
                f"Expected {self.cfg.seq_length} consecutive bins, got {len(bins)}"
            )

        X = np.zeros((1, self.cfg.seq_length, len(FEATURES_6)), dtype=np.float32)
        scrape_counts_per_step: List[Dict[str, int]] = []
        expected_timestamps = [int(b.timestamp) for b in bins]

        for step_idx, bin_res in enumerate(bins):
            for feat_idx, feat in enumerate(FEATURES_6):
                X[0, step_idx, feat_idx] = float(bin_res.feature_values[feat])
            scrape_counts_per_step.append(dict(bin_res.min_scrape_counts_per_feature))

        ts_arr = np.asarray(expected_timestamps, dtype=np.int64)
        validate_telemetry_window(
            X=X,
            timestamps=ts_arr,
            features=FEATURES_6,
            expected_features=FEATURES_6,
            seq_length=self.cfg.seq_length,
            interval_sec=self.cfg.interval_sec,
            scrape_counts_per_step=scrape_counts_per_step,
            min_scrapes_per_bin=self.cfg.min_scrapes_per_bin,
        )

        return TelemetryWindow(
            X=X,
            timestamps=ts_arr,
            features=FEATURES_6,
            namespace=self.cfg.namespace,
            deployment_name=self.cfg.deployment_name,
            container=self.cfg.container,
            scrape_counts_per_step=scrape_counts_per_step,
            source=source,
        )

    def fetch_latest_window_with_bins(
        self,
        end_ts: Optional[int] = None,
    ) -> Tuple[TelemetryWindow, List[AggregatedBinResult]]:
        """Fetch and validate 10 consecutive bins ending at `end_ts`, returning both window & bins."""
        now = int(time.time()) if end_ts is None else int(end_ts)
        aligned_end = (now // self.cfg.interval_sec) * self.cfg.interval_sec
        expected_timestamps = [
            aligned_end - (self.cfg.seq_length - 1 - k) * self.cfg.interval_sec
            for k in range(self.cfg.seq_length)
        ]

        bins = fetch_and_aggregate_range(
            query_fn=self._query_fn,
            timestamps=expected_timestamps,
            namespace=self.cfg.namespace,
            container=self.cfg.container,
            active_pod_metric=self.cfg.active_pod_metric,
            pod_regex=self.cfg.pod_regex,
            interval_sec=self.cfg.interval_sec,
            scrape_interval_sec=self.cfg.scrape_interval_sec,
            features=FEATURES_6,
            min_scrapes_per_bin=self.cfg.min_scrapes_per_bin,
            allow_incomplete_pod_exclusion=self.cfg.allow_incomplete_pod_exclusion,
        )

        win = self.build_window_from_bins(bins, source=f"prometheus:end_ts={aligned_end}")
        return win, list(bins)

    def fetch_latest_window(self, end_ts: Optional[int] = None) -> TelemetryWindow:
        """Fetch and validate the latest 10 consecutive 15-minute observations ending at `end_ts`."""
        win, _ = self.fetch_latest_window_with_bins(end_ts=end_ts)
        return win

    def probe_consecutive_window(
        self,
        end_ts: Optional[int] = None,
        backtrack_bins: int = 1,
    ) -> Dict[str, Any]:
        """Inspect consecutive 15m bin completeness from current aligned time without bridging gaps.

        If `aligned_end` has no complete telemetry yet (e.g., within seconds of a 15m rollover)
        and `backtrack_bins >= 1`, checks up to `backtrack_bins` prior steps for an active
        unbroken 10-bin window before failing closed. Never bridges across missing bins.
        """
        now = int(time.time()) if end_ts is None else int(end_ts)
        aligned_end = (now // self.cfg.interval_sec) * self.cfg.interval_sec

        def _probe_ending_at(anchor_end: int) -> Tuple[int, Optional[int], List[Dict[str, Any]], List[str]]:
            expected_ts = [
                anchor_end - (self.cfg.seq_length - 1 - k) * self.cfg.interval_sec
                for k in range(self.cfg.seq_length)
            ]
            statuses: List[Dict[str, Any]] = []
            errs: List[str] = []
            for ts in expected_ts:
                try:
                    bin_res = self.fetch_single_bin(ts)
                    statuses.append(
                        {
                            "timestamp": ts,
                            "timestamp_iso": datetime.fromtimestamp(ts, tz=timezone.utc).strftime(
                                "%Y-%m-%dT%H:%M:%SZ"
                            ),
                            "complete": True,
                            "min_scrape_count_15m": bin_res.min_scrape_count_15m,
                            "active_pods": list(bin_res.active_pods),
                            "error": None,
                        }
                    )
                except WindowValidationError as exc:
                    msg = str(exc)
                    errs.append(msg)
                    statuses.append(
                        {
                            "timestamp": ts,
                            "timestamp_iso": datetime.fromtimestamp(ts, tz=timezone.utc).strftime(
                                "%Y-%m-%dT%H:%M:%SZ"
                            ),
                            "complete": False,
                            "min_scrape_count_15m": 0,
                            "active_pods": [],
                            "error": msg,
                        }
                    )

            # Count consecutive complete bins walking backward from the newest complete bin.
            # Stop immediately at the newest incomplete/gap bin so broken sequences are never bridged.
            streak = 0
            latest_obs_ts: Optional[int] = None
            seen_complete = False
            for item in reversed(statuses):
                if item["complete"]:
                    if not seen_complete:
                        latest_obs_ts = int(item["timestamp"])
                        seen_complete = True
                    streak += 1
                else:
                    if seen_complete:
                        break
                    # Tail itself is incomplete; stop counting after checking if streak started yet
                    break
            return streak, latest_obs_ts, statuses, errs

        best_anchor = aligned_end
        streak, latest_obs_ts, statuses, errs = _probe_ending_at(aligned_end)

        if streak < self.cfg.seq_length and backtrack_bins > 0:
            for step in range(1, backtrack_bins + 1):
                cand_anchor = aligned_end - step * self.cfg.interval_sec
                c_streak, c_latest, c_statuses, c_errs = _probe_ending_at(cand_anchor)
                if c_streak == self.cfg.seq_length:
                    best_anchor = cand_anchor
                    streak, latest_obs_ts, statuses, errs = c_streak, c_latest, c_statuses, c_errs
                    break

        total_complete_in_window = sum(1 for s in statuses if s["complete"])
        gap_detected = total_complete_in_window > streak
        return {
            "aligned_end_ts": aligned_end,
            "window_anchor_ts": best_anchor,
            "consecutive_valid_bins": streak,
            "total_complete_in_window": total_complete_in_window,
            "latest_observation_ts": latest_obs_ts,
            "gap_detected": gap_detected,
            "bin_statuses": statuses,
            "errors": errs,
        }

    def find_latest_persisted_window(
        self,
        end_ts: Optional[int] = None,
        lookback_hours: int = 72,
        *,
        include_window_data: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Scan Prometheus TSDB inventory for the most recent unbroken 10-bin window.

        Never bridges missing intervals; validates all 6 features via `fetch_latest_window_with_bins`.
        """
        from src.autoscaler.prom_aggregation import build_inventory_promql, build_prom_selector, parse_range_pod_series

        now = int(time.time()) if end_ts is None else int(end_ts)
        aligned_end = (now // self.cfg.interval_sec) * self.cfg.interval_sec
        lookback_bins = max(self.cfg.seq_length, (lookback_hours * 3600) // self.cfg.interval_sec)
        start_ts = aligned_end - lookback_bins * self.cfg.interval_sec

        sel = build_prom_selector(
            namespace=self.cfg.namespace,
            container=self.cfg.container,
            pod_regex=self.cfg.pod_regex,
        )
        inv_payload = self._query_fn(
            "query_range",
            {
                "query": build_inventory_promql(self.cfg.active_pod_metric, sel),
                "start": str(start_ts),
                "end": str(aligned_end),
                "step": str(self.cfg.interval_sec),
            },
        )
        inv_by_ts = parse_range_pod_series(
            inv_payload, self.cfg.namespace, self.cfg.container, self.cfg.active_pod_metric
        )
        candidate_ts = sorted(ts for ts, pods in inv_by_ts.items() if pods)
        if len(candidate_ts) < self.cfg.seq_length:
            return None

        # Walk backward through candidate endpoints requiring exact 10 consecutive 900s timestamps
        ts_set = set(candidate_ts)
        for idx in range(len(candidate_ts) - 1, self.cfg.seq_length - 2, -1):
            anchor = candidate_ts[idx]
            if not all((anchor - k * self.cfg.interval_sec) in ts_set for k in range(self.cfg.seq_length)):
                continue
            try:
                win, bins = self.fetch_latest_window_with_bins(end_ts=anchor)
                res: Dict[str, Any] = {
                    "available": True,
                    "window_end_ts": anchor,
                    "window_start_iso": win.window_start_iso,
                    "window_end_iso": win.window_end_iso,
                    "target_timestamp": datetime.fromtimestamp(
                        anchor + self.cfg.interval_sec, tz=timezone.utc
                    ).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
                if include_window_data:
                    res["window"] = win
                    res["bins"] = bins
                return res
            except WindowValidationError:
                continue
        return None
