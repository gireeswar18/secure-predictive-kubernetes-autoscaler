"""Scheduled 15-minute multi-pod Prometheus telemetry collector for `workload-primary`
in namespace `lstm-experiments` (prepares 10-timestep input sequences matching
the exact 6-feature order of the trained Bitbrains LSTM/BiLSTM models).

Uses the shared aggregation and completeness validation pipeline in
`src/autoscaler/prom_aggregation.py` so offline collection and live autoscaling
compute identical per-replica observations across all active pods.

NOTE: Must only be executed when explicitly starting collection.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.parse

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np

from src.autoscaler.config import FEATURES_6 as _FEATURES_6_TUPLE
from src.autoscaler.prom_aggregation import (
    PromQueryFn,
    WindowValidationError,
    fetch_and_aggregate_single_bin,
)
from src.autoscaler.prom_window_fetcher import validate_telemetry_window


FEATURES_6: List[str] = list(_FEATURES_6_TUPLE)

DEFAULT_NAMESPACE = "lstm-experiments"
DEFAULT_CONTAINER = "workload-engine"
DEFAULT_ACTIVE_POD_METRIC = "workload_pod_active"
DEFAULT_MIN_SCRAPES = 50
DEFAULT_SEQ_LENGTH = 10
INTERVAL_SEC = 900  # 15 minutes
DEFAULT_SCRAPE_INTERVAL_SEC = 15
DEFAULT_KUBECTL_PROM_SERVICE = "project-system/services/prometheus:9090"


def prom_get(
    endpoint: str,
    params: Dict[str, str],
    kubectl_prom_service: str = DEFAULT_KUBECTL_PROM_SERVICE,
    timeout_sec: float = 10.0,
) -> Dict[str, Any]:
    """Query Prometheus HTTP API via `kubectl get --raw` service proxy."""
    qs = urllib.parse.urlencode(params)
    raw = subprocess.check_output(
        [
            "kubectl",
            "get",
            "--raw",
            f"/api/v1/namespaces/{kubectl_prom_service}/proxy/api/v1/{endpoint}?{qs}",
        ],
        text=True,
        timeout=timeout_sec,
    )
    payload = json.loads(raw)
    if payload.get("status") != "success":
        raise WindowValidationError(f"Prometheus query failed on {endpoint}: {payload}")
    return payload


def prom_query_at(expr: str, eval_ts: int) -> Dict[str, Any]:
    """Query Prometheus /api/v1/query via kubectl proxy at an exact Unix epoch timestamp."""
    return prom_get("query", {"query": expr, "time": str(eval_ts)})


def collect_step(
    eval_ts: int,
    namespace: str = DEFAULT_NAMESPACE,
    container: str = DEFAULT_CONTAINER,
    min_scrapes_per_bin: int = DEFAULT_MIN_SCRAPES,
    active_pod_metric: str = DEFAULT_ACTIVE_POD_METRIC,
    allow_incomplete_pod_exclusion: bool = False,
    query_fn: Optional[PromQueryFn] = None,
) -> Dict[str, Any]:
    """Collect one validated 15-minute multi-pod observation across all six features."""
    qfn = query_fn or prom_get
    bin_res = fetch_and_aggregate_single_bin(
        query_fn=qfn,
        eval_ts=int(eval_ts),
        namespace=namespace,
        container=container,
        active_pod_metric=active_pod_metric,
        pod_regex=None,
        interval_sec=INTERVAL_SEC,
        scrape_interval_sec=DEFAULT_SCRAPE_INTERVAL_SEC,
        features=FEATURES_6,
        min_scrapes_per_bin=min_scrapes_per_bin,
        allow_incomplete_pod_exclusion=allow_incomplete_pod_exclusion,
    )

    row: Dict[str, Any] = {
        "time_stamp": int(bin_res.timestamp),
        "iso_time": datetime.fromtimestamp(bin_res.timestamp, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "namespace": namespace,
        "container": container,
        "active_pod_count": len(bin_res.active_pods),
        "included_pod_count": len(bin_res.included_pods),
        "active_pods": ",".join(bin_res.active_pods),
        "included_pods": ",".join(bin_res.included_pods),
        "aggregation_method": "per_pod_sample_weighted_then_equal_pod_mean",
    }
    for feat in FEATURES_6:
        row[feat] = float(bin_res.feature_values[feat])

    row["min_scrape_count_15m"] = int(bin_res.min_scrape_count_15m)
    row["scrape_counts_json"] = json.dumps(bin_res.min_scrape_counts_per_feature)
    row["is_complete"] = True
    row["validation_error"] = ""
    return row


def build_verified_sequence(
    rows: Sequence[Dict[str, Any]],
    seq_length: int = DEFAULT_SEQ_LENGTH,
    interval_sec: int = INTERVAL_SEC,
    min_scrapes_per_bin: int = DEFAULT_MIN_SCRAPES,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, int]]]:
    """Build and validate a contiguous `(1, seq_length, 6)` sequence from complete observations.

    Requires `seq_length` consecutive complete observations; any incomplete bin or
    timestamp gap rejects sequence construction with `WindowValidationError`.
    """
    if len(rows) < seq_length:
        raise WindowValidationError(
            f"Need {seq_length} consecutive complete observations, got {len(rows)}"
        )

    window_rows = list(rows[-seq_length:])
    X_seq = np.zeros((1, seq_length, len(FEATURES_6)), dtype=np.float32)
    timestamps = np.zeros((seq_length,), dtype=np.int64)
    scrape_counts_per_step: List[Dict[str, int]] = []

    for idx, row in enumerate(window_rows):
        if not bool(row.get("is_complete", False)):
            raise WindowValidationError(
                f"Incomplete 15m bin at step={idx} ts={row.get('time_stamp')}: "
                f"{row.get('validation_error') or 'marked incomplete'}"
            )
        timestamps[idx] = int(row["time_stamp"])
        for f_idx, feat in enumerate(FEATURES_6):
            X_seq[0, idx, f_idx] = float(row[feat])

        raw_counts = row.get("scrape_counts_json")
        if isinstance(raw_counts, str) and raw_counts:
            parsed_counts = {str(k): int(v) for k, v in json.loads(raw_counts).items()}
        else:
            cnt = int(row.get("min_scrape_count_15m", 0))
            parsed_counts = {feat: cnt for feat in FEATURES_6}
        scrape_counts_per_step.append(parsed_counts)

    validate_telemetry_window(
        X=X_seq,
        timestamps=timestamps,
        features=FEATURES_6,
        expected_features=FEATURES_6,
        seq_length=seq_length,
        interval_sec=interval_sec,
        scrape_counts_per_step=scrape_counts_per_step,
        min_scrapes_per_bin=min_scrapes_per_bin,
    )
    return X_seq, timestamps, scrape_counts_per_step


def collect_sequence(
    timestamps: Sequence[int],
    namespace: str = DEFAULT_NAMESPACE,
    container: str = DEFAULT_CONTAINER,
    min_scrapes_per_bin: int = DEFAULT_MIN_SCRAPES,
    active_pod_metric: str = DEFAULT_ACTIVE_POD_METRIC,
    allow_incomplete_pod_exclusion: bool = False,
    query_fn: Optional[PromQueryFn] = None,
) -> Tuple[List[Dict[str, Any]], np.ndarray, np.ndarray]:
    """Collect and validate a sequence across explicit aligned epoch timestamps."""
    rows: List[Dict[str, Any]] = []
    for step_idx, ts in enumerate(timestamps):
        row = collect_step(
            eval_ts=int(ts),
            namespace=namespace,
            container=container,
            min_scrapes_per_bin=min_scrapes_per_bin,
            active_pod_metric=active_pod_metric,
            allow_incomplete_pod_exclusion=allow_incomplete_pod_exclusion,
            query_fn=query_fn,
        )
        row["step_index"] = step_idx
        rows.append(row)

    X_seq, ts_arr, _ = build_verified_sequence(
        rows=rows,
        seq_length=len(timestamps),
        interval_sec=INTERVAL_SEC,
        min_scrapes_per_bin=min_scrapes_per_bin,
    )
    return rows, X_seq, ts_arr


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect consecutive 15-minute multi-pod Prometheus observations.")
    parser.add_argument("--steps", type=int, default=DEFAULT_SEQ_LENGTH, help="Number of 15-minute steps to collect (default: 10).")
    parser.add_argument("--namespace", default=DEFAULT_NAMESPACE)
    parser.add_argument("--container", default=DEFAULT_CONTAINER)
    parser.add_argument("--active-pod-metric", default=DEFAULT_ACTIVE_POD_METRIC)
    parser.add_argument("--min-scrapes", type=int, default=DEFAULT_MIN_SCRAPES)
    parser.add_argument("--allow-incomplete-pod-exclusion", action="store_true")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/k8s_live_collection/workload_primary"),
    )
    args = parser.parse_args()

    import pandas as pd

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []

    now = int(time.time())
    first_tick = ((now // INTERVAL_SEC) + 1) * INTERVAL_SEC

    for step_idx in range(args.steps):
        target_ts = first_tick + step_idx * INTERVAL_SEC
        sleep_sec = target_ts - time.time()
        if sleep_sec > 0:
            time.sleep(sleep_sec + 2.0)  # +2s buffer so the boundary scrape lands in TSDB

        try:
            row = collect_step(
                eval_ts=target_ts,
                namespace=args.namespace,
                container=args.container,
                min_scrapes_per_bin=args.min_scrapes,
                active_pod_metric=args.active_pod_metric,
                allow_incomplete_pod_exclusion=args.allow_incomplete_pod_exclusion,
            )
            print(
                f"[{step_idx + 1}/{args.steps}] ts={row['iso_time']} | active_pods={row['active_pod_count']} | "
                f"min_scrapes={row['min_scrape_count_15m']} | "
                + ", ".join(f"{f}={row[f]:.4f}" for f in FEATURES_6),
                flush=True,
            )
        except WindowValidationError as exc:
            iso_time = datetime.fromtimestamp(target_ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            row = {
                "time_stamp": int(target_ts),
                "iso_time": iso_time,
                "namespace": args.namespace,
                "container": args.container,
                "active_pod_count": 0,
                "included_pod_count": 0,
                "active_pods": "",
                "included_pods": "",
                "aggregation_method": "per_pod_sample_weighted_then_equal_pod_mean",
                **{f: float("nan") for f in FEATURES_6},
                "min_scrape_count_15m": 0,
                "scrape_counts_json": json.dumps({f: 0 for f in FEATURES_6}),
                "is_complete": False,
                "validation_error": str(exc),
            }
            print(f"[{step_idx + 1}/{args.steps}] ts={iso_time} | INCOMPLETE: {exc}", flush=True)

        row["step_index"] = step_idx
        rows.append(row)
        pd.DataFrame(rows).to_csv(args.out_dir / "workload_primary_15m_observations.csv", index=False)

    sequence_ready = False
    sequence_error = ""
    if len(rows) >= DEFAULT_SEQ_LENGTH:
        try:
            X_seq, ts_arr, _ = build_verified_sequence(
                rows=rows,
                seq_length=DEFAULT_SEQ_LENGTH,
                interval_sec=INTERVAL_SEC,
                min_scrapes_per_bin=args.min_scrapes,
            )
            np.savez_compressed(
                args.out_dir / "workload_primary_sequence_L10.npz",
                X=X_seq,
                timestamps=ts_arr,
                features=np.asarray(FEATURES_6),
            )
            sequence_ready = True
        except WindowValidationError as exc:
            sequence_error = str(exc)

    meta = {
        "namespace": args.namespace,
        "container": args.container,
        "active_pod_metric": args.active_pod_metric,
        "aggregation_method": "per_pod_sample_weighted_then_equal_pod_mean",
        "min_scrapes_per_bin": args.min_scrapes,
        "allow_incomplete_pod_exclusion": bool(args.allow_incomplete_pod_exclusion),
        "interval_sec": INTERVAL_SEC,
        "steps_collected": len(rows),
        "complete_steps_collected": sum(1 for r in rows if r.get("is_complete")),
        "sequence_ready": sequence_ready,
        "sequence_error": sequence_error,
        "features_order": FEATURES_6,
        "start_ts": rows[0]["time_stamp"] if rows else None,
        "end_ts": rows[-1]["time_stamp"] if rows else None,
    }
    (args.out_dir / "collection_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
