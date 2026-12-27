"""Run live Kubernetes CPU prediction (+15 min horizon) on the collected
10-timestep `workload-primary` sequence using the trained Bitbrains LSTM and BiLSTM models.

Strictly read-only with respect to:
- `outputs/bitbrains_lstm/` and `outputs/bitbrains_bilstm/`
- `outputs/k8s_live_collection/workload_primary/workload_primary_sequence_L10.npz`
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "outputs" / "k8s_live_collection" / "workload_primary"
NPZ_PATH = INPUT_DIR / "workload_primary_sequence_L10.npz"
OBS_CSV_PATH = INPUT_DIR / "workload_primary_15m_observations.csv"
META_JSON_PATH = INPUT_DIR / "collection_metadata.json"
OUT_DIR = INPUT_DIR / "predictions"

EXPECTED_FEATURES: List[str] = [
    "cpu_util_percent",
    "mem_util_percent",
    "net_in_bps",
    "net_out_bps",
    "disk_read_bytes_per_sec",
    "disk_write_bytes_per_sec",
]
EXPECTED_SHAPE = (1, 10, 6)
INTERVAL_SEC = 900
HORIZON_STEPS = 1

MODELS = [
    {
        "model_id": "bitbrains_lstm",
        "model_label": "Bitbrains Unidirectional LSTM",
        "dir": ROOT / "outputs" / "bitbrains_lstm",
    },
    {
        "model_id": "bitbrains_bilstm",
        "model_label": "Bitbrains Bidirectional LSTM (BiLSTM)",
        "dir": ROOT / "outputs" / "bitbrains_bilstm",
    },
]


class CPUForecastLSTM(nn.Module):
    """Unified CPU forecasting architecture matching saved training checkpoints."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
        head_hidden: int,
        bidirectional: bool,
    ) -> None:
        super().__init__()
        self.bidirectional = bidirectional
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        repr_dim = hidden_size * (2 if bidirectional else 1)
        self.norm = nn.LayerNorm(repr_dim)
        self.head = nn.Sequential(
            nn.Linear(repr_dim, head_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h_n, _) = self.lstm(x)
        if self.bidirectional:
            rep = torch.cat((h_n[-2], h_n[-1]), dim=-1)
        else:
            rep = h_n[-1]
        return self.head(self.norm(rep))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot_readonly_files() -> Dict[str, Tuple[int, int, str]]:
    files = [NPZ_PATH, OBS_CSV_PATH, META_JSON_PATH]
    for m in MODELS:
        d = m["dir"]
        files.extend([d / "model_checkpoint.pt", d / "scaler_x.joblib", d / "scaler_y.joblib", d / "config.json"])
    return {str(p): (int(p.stat().st_size), int(p.stat().st_mtime_ns), sha256_file(p)) for p in files}


def load_and_validate_model(model_dir: Path, expected_features: List[str]) -> Tuple[CPUForecastLSTM, Any, Any, Dict[str, Any]]:
    cfg_path = model_dir / "config.json"
    ckpt_path = model_dir / "model_checkpoint.pt"
    sx_path = model_dir / "scaler_x.joblib"
    sy_path = model_dir / "scaler_y.joblib"

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    scaler_x = joblib.load(sx_path)
    scaler_y = joblib.load(sy_path)

    if list(cfg["features"]) != expected_features:
        raise ValueError(f"Feature mismatch in {cfg_path}: {cfg['features']} != {expected_features}")
    if list(ckpt["features"]) != expected_features:
        raise ValueError(f"Feature mismatch in {ckpt_path}: {ckpt['features']} != {expected_features}")
    if cfg.get("target_feature") != "cpu_util_percent" or ckpt.get("target") != "cpu_util_percent":
        raise ValueError(f"Target feature mismatch in {model_dir}")
    if int(cfg["seq_length"]) != EXPECTED_SHAPE[1] or int(ckpt["seq_length"]) != EXPECTED_SHAPE[1]:
        raise ValueError(f"Sequence length mismatch in {model_dir}")
    if int(cfg["sampling_interval_sec"]) != INTERVAL_SEC or int(ckpt["interval_sec"]) != INTERVAL_SEC:
        raise ValueError(f"Sampling interval mismatch in {model_dir}")
    if int(cfg["horizon_steps"]) != HORIZON_STEPS or int(ckpt["horizon_steps"]) != HORIZON_STEPS:
        raise ValueError(f"Horizon mismatch in {model_dir}")
    if int(scaler_x.n_features_in_) != EXPECTED_SHAPE[2]:
        raise ValueError(f"scaler_x n_features_in_={scaler_x.n_features_in_} != {EXPECTED_SHAPE[2]}")
    if int(scaler_y.n_features_in_) != 1:
        raise ValueError(f"scaler_y n_features_in_={scaler_y.n_features_in_} != 1")

    arch = cfg["architecture"]
    if bool(arch["bidirectional"]) != bool(ckpt["bidirectional"]):
        raise ValueError(f"Bidirectional flag mismatch between config and checkpoint in {model_dir}")

    model = CPUForecastLSTM(
        input_size=int(arch["input_size"]),
        hidden_size=int(arch["hidden_size"]),
        num_layers=int(arch["num_layers"]),
        dropout=float(arch["dropout"]),
        head_hidden=int(arch["head_hidden"]),
        bidirectional=bool(arch["bidirectional"]),
    ).cpu()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    if model.count_parameters() != int(arch["num_parameters"]):
        raise ValueError(f"Parameter count mismatch in {model_dir}")

    return model, scaler_x, scaler_y, cfg


def main() -> None:
    pre_snap = snapshot_readonly_files()

    # 1. Load & validate NPZ input
    npz = np.load(NPZ_PATH, allow_pickle=False)
    for req_key in ("X", "timestamps", "features"):
        if req_key not in npz:
            raise KeyError(f"Missing key '{req_key}' in {NPZ_PATH}")

    X_raw = npz["X"]
    timestamps = npz["timestamps"].astype(np.int64)
    npz_features = [str(f) for f in npz["features"].tolist()]

    if tuple(X_raw.shape) != EXPECTED_SHAPE:
        raise ValueError(f"Unexpected input shape {X_raw.shape}; expected {EXPECTED_SHAPE}")
    if not np.isfinite(X_raw).all():
        raise ValueError("Input sequence X contains NaN or Inf values")
    if npz_features != EXPECTED_FEATURES:
        raise ValueError(f"NPZ feature order mismatch: {npz_features} != {EXPECTED_FEATURES}")

    diffs = np.diff(timestamps)
    if not (diffs == INTERVAL_SEC).all():
        raise ValueError(f"Non-900s timestamp intervals in NPZ: {diffs.tolist()}")

    obs_df = pd.read_csv(OBS_CSV_PATH)
    col_meta = json.loads(META_JSON_PATH.read_text(encoding="utf-8"))

    target_ts = int(timestamps[-1] + HORIZON_STEPS * INTERVAL_SEC)
    target_iso = datetime.fromtimestamp(target_ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    window_start_iso = datetime.fromtimestamp(int(timestamps[0]), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    window_end_iso = datetime.fromtimestamp(int(timestamps[-1]), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    last_input_cpu = float(X_raw[0, -1, 0])

    input_validation = {
        "npz_path": str(NPZ_PATH),
        "shape": list(X_raw.shape),
        "dtype": str(X_raw.dtype),
        "all_values_finite": bool(np.isfinite(X_raw).all()),
        "features": npz_features,
        "feature_order_matches_training": True,
        "timestamps_contiguous_900s": True,
        "window_start_ts": int(timestamps[0]),
        "window_start_iso": window_start_iso,
        "window_end_ts": int(timestamps[-1]),
        "window_end_iso": window_end_iso,
        "prediction_target_ts": target_ts,
        "prediction_target_iso": target_iso,
        "prediction_horizon_min": 15,
        "last_observed_cpu_util_percent": round(last_input_cpu, 6),
        "incomplete_observations_in_window": int((obs_df["min_scrape_count_15m"] < 60).sum()),
        "step6_scrape_count_note": "Step 6 (2026-12-10T13:30:00Z) has 38/60 scrapes; all other 9 steps have 60/60 scrapes.",
    }

    # 2. Load each model & run inference with its own scalers
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prediction_rows: List[Dict[str, Any]] = []
    model_results: List[Dict[str, Any]] = []

    for spec in MODELS:
        model_dir = spec["dir"]
        model, scaler_x, scaler_y, cfg = load_model_validate = load_and_validate_model(model_dir, npz_features)

        X_scaled = scaler_x.transform(X_raw.reshape(-1, 6)).reshape(EXPECTED_SHAPE).astype(np.float32)
        x_tensor = torch.from_numpy(X_scaled)

        with torch.no_grad():
            t0_first = time.perf_counter()
            pred_scaled = model(x_tensor).cpu().numpy().reshape(-1, 1)
            first_infer_ms = (time.perf_counter() - t0_first) * 1000.0

            # Warmup + repeated latency benchmark (single-sample CPU)
            for _ in range(30):
                _ = model(x_tensor)
            lat_ms: List[float] = []
            for _ in range(500):
                t0 = time.perf_counter()
                _ = model(x_tensor)
                lat_ms.append((time.perf_counter() - t0) * 1000.0)

        pred_cpu_pct = float(scaler_y.inverse_transform(pred_scaled).ravel()[0])
        if not np.isfinite(pred_cpu_pct):
            raise ValueError(f"Non-finite prediction returned by {spec['model_id']}")

        lat_arr = np.asarray(lat_ms, dtype=np.float64)
        z_input = scaler_x.transform(X_raw.reshape(-1, 6))
        z_stats = {
            feat: {
                "z_min": round(float(z_input[:, fi].min()), 4),
                "z_mean": round(float(z_input[:, fi].mean()), 4),
                "z_max": round(float(z_input[:, fi].max()), 4),
            }
            for fi, feat in enumerate(EXPECTED_FEATURES)
        }

        row = {
            "model_id": spec["model_id"],
            "model_label": spec["model_label"],
            "model_load_status": "loaded_and_verified",
            "input_validation_status": "valid",
            "namespace": col_meta["namespace"],
            "pod": col_meta["pod"],
            "container": col_meta["container"],
            "window_start_iso": window_start_iso,
            "window_end_iso": window_end_iso,
            "prediction_target_iso": target_iso,
            "prediction_horizon_minutes": 15,
            "last_observed_cpu_util_percent": round(last_input_cpu, 4),
            "predicted_cpu_util_percent": round(pred_cpu_pct, 4),
            "delta_vs_last_observed_pct": round(pred_cpu_pct - last_input_cpu, 4),
            "predicted_scaled_value": round(float(pred_scaled.ravel()[0]), 6),
            "single_call_latency_ms": round(first_infer_ms, 4),
            "mean_inference_latency_ms": round(float(lat_arr.mean()), 4),
            "p50_inference_latency_ms": round(float(np.percentile(lat_arr, 50)), 4),
            "p95_inference_latency_ms": round(float(np.percentile(lat_arr, 95)), 4),
            "num_parameters": int(model.count_parameters()),
        }
        prediction_rows.append(row)
        model_results.append(
            {
                **row,
                "checkpoint_path": str(model_dir / "model_checkpoint.pt"),
                "scaler_x_path": str(model_dir / "scaler_x.joblib"),
                "scaler_y_path": str(model_dir / "scaler_y.joblib"),
                "input_z_scores_under_training_scaler": z_stats,
            }
        )

    post_snap = snapshot_readonly_files()
    if pre_snap != post_snap:
        raise RuntimeError("Read-only artifact integrity check failed!")

    pred_csv = OUT_DIR / "live_cpu_predictions.csv"
    pred_json = OUT_DIR / "live_cpu_predictions.json"

    pd.DataFrame(prediction_rows).to_csv(pred_csv, index=False)
    payload = {
        "prediction_task": "live_kubernetes_cpu_forecast_next_15m",
        "source_metadata": col_meta,
        "input_validation": input_validation,
        "readonly_integrity_verified": True,
        "predictions": model_results,
    }
    pred_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=== LIVE KUBERNETES CPU PREDICTION (+15m HORIZON) ===")
    print(f"Target Pod: {col_meta['namespace']}/{col_meta['pod']} ({col_meta['container']})")
    print(f"Input Window: {window_start_iso} -> {window_end_iso} (L=10, 900s)")
    print(f"Prediction Horizon Target: {target_iso} (+15 minutes)")
    print(f"Last Observed CPU (14:15:00Z): {last_input_cpu:.4f}%\n")
    print(pd.DataFrame(prediction_rows)[["model_id", "predicted_cpu_util_percent", "delta_vs_last_observed_pct", "mean_inference_latency_ms", "p95_inference_latency_ms", "model_load_status", "input_validation_status"]].to_string(index=False))
    print(f"\nSaved CSV -> {pred_csv}")
    print(f"Saved JSON -> {pred_json}")


if __name__ == "__main__":
    main()
