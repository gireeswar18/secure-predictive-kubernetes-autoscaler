"""Validate live Kubernetes CPU predictions for `2026-12-10T14:30:00Z` against
historical Prometheus ground truth for `workload-primary`.

Read-only with respect to:
- `outputs/bitbrains_lstm/` and `outputs/bitbrains_bilstm/`
- `outputs/k8s_live_collection/workload_primary/workload_primary_*`
- `outputs/k8s_live_collection/workload_primary/predictions/live_cpu_predictions.*`
- All Kubernetes/Prometheus configurations.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import urllib.parse

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
LIVE_DIR = ROOT / "outputs" / "k8s_live_collection" / "workload_primary"
PRED_DIR = LIVE_DIR / "predictions"
PRED_CSV = PRED_DIR / "live_cpu_predictions.csv"
PRED_JSON = PRED_DIR / "live_cpu_predictions.json"

TARGET_ISO = "2026-12-10T14:30:00Z"
TARGET_TS = 1796913000
WINDOW_START_TS = 1796912100  # 2026-12-10T14:15:00Z


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def snapshot_protected_files() -> dict:
    paths = [
        LIVE_DIR / "workload_primary_15m_observations.csv",
        LIVE_DIR / "workload_primary_sequence_L10.npz",
        LIVE_DIR / "collection_metadata.json",
        PRED_CSV,
        PRED_JSON,
        ROOT / "outputs" / "bitbrains_lstm" / "model_checkpoint.pt",
        ROOT / "outputs" / "bitbrains_lstm" / "scaler_x.joblib",
        ROOT / "outputs" / "bitbrains_lstm" / "scaler_y.joblib",
        ROOT / "outputs" / "bitbrains_bilstm" / "model_checkpoint.pt",
        ROOT / "outputs" / "bitbrains_bilstm" / "scaler_x.joblib",
        ROOT / "outputs" / "bitbrains_bilstm" / "scaler_y.joblib",
    ]
    return {str(p): (int(p.stat().st_size), int(p.stat().st_mtime_ns), sha256_file(p)) for p in paths}


def prom_get(endpoint: str, params: dict) -> dict:
    qs = urllib.parse.urlencode(params)
    raw = subprocess.check_output(
        ["kubectl", "get", "--raw", f"/api/v1/namespaces/project-system/services/prometheus:9090/proxy/api/v1/{endpoint}?{qs}"],
        text=True,
    )
    payload = json.loads(raw)
    if payload.get("status") != "success":
        raise RuntimeError(f"Prometheus API failure on {endpoint}: {payload}")
    return payload


def main() -> None:
    pre_snap = snapshot_protected_files()

    pred_meta = json.loads(PRED_JSON.read_text(encoding="utf-8"))
    pred_df = pd.read_csv(PRED_CSV)

    ns = str(pred_meta["source_metadata"]["namespace"])
    pod = str(pred_meta["source_metadata"]["pod"])
    ctr = str(pred_meta["source_metadata"]["container"])
    inst = str(pred_meta["source_metadata"]["exporter_instance"])
    assert int(pred_meta["input_validation"]["prediction_target_ts"]) == TARGET_TS
    assert str(pred_meta["input_validation"]["prediction_target_iso"]) == TARGET_ISO

    sel = f'namespace="{ns}",pod="{pod}",container="{ctr}",instance="{inst}"'
    avg_expr = f"avg_over_time(cpu_util_percent{{{sel}}}[15m])"
    cnt_expr = f"count_over_time(cpu_util_percent{{{sel}}}[15m])"

    avg_res = prom_get("query", {"query": avg_expr, "time": str(TARGET_TS)})["data"]["result"]
    cnt_res = prom_get("query", {"query": cnt_expr, "time": str(TARGET_TS)})["data"]["result"]
    if len(avg_res) != 1:
        raise RuntimeError(f"Expected 1 result for `{avg_expr}` at {TARGET_TS}, got {len(avg_res)}: {avg_res}")

    actual_cpu = float(avg_res[0]["value"][1])
    scrape_count = int(float(cnt_res[0]["value"][1])) if cnt_res else 0

    # Inspect raw timestamps inside (14:15Z, 14:30Z] to document exact scrape coverage
    qr = prom_get(
        "query_range",
        {"query": f"cpu_util_percent{{{sel}}}", "start": str(WINDOW_START_TS + 1), "end": str(TARGET_TS), "step": "15s"},
    )["data"]["result"]
    raw_points = qr[0]["values"] if qr else []
    min_raw = min(float(v[1]) for v in raw_points) if raw_points else None
    max_raw = max(float(v[1]) for v in raw_points) if raw_points else None

    last_obs_cpu = float(pred_meta["input_validation"]["last_observed_cpu_util_percent"])
    rows = []
    for _, p_row in pred_df.iterrows():
        pred_val = float(p_row["predicted_cpu_util_percent"])
        err = pred_val - actual_cpu
        abs_err = abs(err)
        rows.append(
            {
                "model_id": str(p_row["model_id"]),
                "model_label": str(p_row["model_label"]),
                "namespace": ns,
                "pod": pod,
                "container": ctr,
                "exporter_instance": inst,
                "target_ts": TARGET_TS,
                "target_iso": TARGET_ISO,
                "actual_cpu_util_percent": round(actual_cpu, 4),
                "predicted_cpu_util_percent": round(pred_val, 4),
                "signed_error_pct": round(err, 4),
                "absolute_error_pct": round(abs_err, 4),
                "relative_error_pct": round((abs_err / actual_cpu) * 100.0, 4) if actual_cpu > 0 else None,
                "prom_scrapes_in_15m_window": scrape_count,
                "expected_scrapes_15m": 60,
            }
        )

    # Add Persistence Baseline reference row
    pers_err = last_obs_cpu - actual_cpu
    pers_abs = abs(pers_err)
    rows.append(
        {
            "model_id": "persistence_baseline",
            "model_label": "Persistence Baseline (14:15:00Z -> 14:30:00Z)",
            "namespace": ns,
            "pod": pod,
            "container": ctr,
            "exporter_instance": inst,
            "target_ts": TARGET_TS,
            "target_iso": TARGET_ISO,
            "actual_cpu_util_percent": round(actual_cpu, 4),
            "predicted_cpu_util_percent": round(last_obs_cpu, 4),
            "signed_error_pct": round(pers_err, 4),
            "absolute_error_pct": round(pers_abs, 4),
            "relative_error_pct": round((pers_abs / actual_cpu) * 100.0, 4) if actual_cpu > 0 else None,
            "prom_scrapes_in_15m_window": scrape_count,
            "expected_scrapes_15m": 60,
        }
    )

    out_csv = PRED_DIR / "live_prediction_validation.csv"
    out_json = PRED_DIR / "live_prediction_validation.json"
    val_df = pd.DataFrame(rows)
    val_df.to_csv(out_csv, index=False)

    post_snap = snapshot_protected_files()
    if pre_snap != post_snap:
        raise RuntimeError("Protected files were modified!")

    payload = {
        "validation_target": {
            "namespace": ns,
            "pod": pod,
            "container": ctr,
            "exporter_instance": inst,
            "target_ts": TARGET_TS,
            "target_iso": TARGET_ISO,
            "window_interval": "2026-12-10T14:15:00Z -> 2026-12-10T14:30:00Z",
            "promql_avg": avg_expr,
            "promql_count": cnt_expr,
        },
        "ground_truth": {
            "actual_cpu_util_percent_exact": actual_cpu,
            "actual_cpu_util_percent_rounded": round(actual_cpu, 4),
            "scrapes_observed": scrape_count,
            "expected_scrapes_15m": 60,
            "window_raw_min_cpu_pct": round(min_raw, 4) if min_raw is not None else None,
            "window_raw_max_cpu_pct": round(max_raw, 4) if max_raw is not None else None,
            "completeness_note": (
                f"Historical Prometheus data for {TARGET_ISO} is present with {scrape_count}/60 scrapes "
                "(CPU_DENOMINATOR=limits, instance=10.244.0.11:9100)."
            ),
        },
        "comparison": rows,
        "protected_artifacts_unchanged": True,
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=== LIVE PREDICTION VALIDATION (2026-12-10T14:30:00Z) ===")
    print(f"Actual 15m Avg CPU: {actual_cpu:.4f}% ({scrape_count}/60 scrapes)")
    print(val_df[["model_id", "actual_cpu_util_percent", "predicted_cpu_util_percent", "signed_error_pct", "absolute_error_pct"]].to_string(index=False))
    print(f"\nSaved CSV -> {out_csv}")
    print(f"Saved JSON -> {out_json}")


if __name__ == "__main__":
    main()
