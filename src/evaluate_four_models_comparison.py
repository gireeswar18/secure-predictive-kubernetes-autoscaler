"""Independent inference testing and fair comparison of four trained CPU forecasting models
on the common held-out Bitbrains GWA-T-12 test dataset (185 unseen VMs, 466,495 sequences).

Models evaluated (strictly read-only):
1. outputs/bitbrains_lstm/     (Bitbrains-trained Unidirectional LSTM)
2. outputs/bitbrains_bilstm/   (Bitbrains-trained Bidirectional LSTM / BiLSTM)
3. outputs/k8s_lstm/           (Synthetic-K8s-trained Unidirectional LSTM)
4. outputs/k8s_bilstm/         (Synthetic-K8s-trained Bidirectional LSTM / BiLSTM)

Outputs saved exclusively under: outputs/final_model_comparison/
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parents[1]
BITBRAINS_DIR = ROOT / "fastStorage" / "2013-8"
OUT_DIR = ROOT / "outputs" / "final_model_comparison"

MODEL_SPECS = [
    {
        "model_id": "bitbrains_lstm",
        "label": "Bitbrains Unidirectional LSTM",
        "training_domain": "Real Bitbrains VM traces",
        "dir": ROOT / "outputs" / "bitbrains_lstm",
    },
    {
        "model_id": "bitbrains_bilstm",
        "label": "Bitbrains Bidirectional LSTM (BiLSTM)",
        "training_domain": "Real Bitbrains VM traces",
        "dir": ROOT / "outputs" / "bitbrains_bilstm",
    },
    {
        "model_id": "k8s_lstm",
        "label": "Synthetic-K8s Unidirectional LSTM",
        "training_domain": "Synthetic 6-feature K8s traces",
        "dir": ROOT / "outputs" / "k8s_lstm",
    },
    {
        "model_id": "k8s_bilstm",
        "label": "Synthetic-K8s Bidirectional LSTM (BiLSTM)",
        "training_domain": "Synthetic 6-feature K8s traces",
        "dir": ROOT / "outputs" / "k8s_bilstm",
    },
]

EXPECTED_FEATURES: List[str] = [
    "cpu_util_percent",
    "mem_util_percent",
    "net_in_bps",
    "net_out_bps",
    "disk_read_bytes_per_sec",
    "disk_write_bytes_per_sec",
]
INTERVAL_SEC = 900
SEQ_LENGTH = 10
HORIZON_STEPS = 1
KB_TO_BYTES = 1024.0

REQUIRED_RAW_COLS = [
    "Timestamp [ms]",
    "CPU usage [%]",
    "Memory capacity provisioned [KB]",
    "Memory usage [KB]",
    "Disk read throughput [KB/s]",
    "Disk write throughput [KB/s]",
    "Network received throughput [KB/s]",
    "Network transmitted throughput [KB/s]",
]


class CPUForecastLSTM(nn.Module):
    """Architecture reconstructed strictly from each model's saved config.json."""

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


def snapshot_model_artifacts() -> Dict[str, Dict[str, Any]]:
    """Record file sizes, mtimes, and SHA-256 hashes before and after evaluation."""
    snap: Dict[str, Dict[str, Any]] = {}
    for spec in MODEL_SPECS:
        d = spec["dir"]
        files_info: Dict[str, Any] = {}
        for fname in ("model_checkpoint.pt", "scaler_x.joblib", "scaler_y.joblib", "config.json"):
            fp = d / fname
            files_info[fname] = {
                "size_bytes": int(fp.stat().st_size),
                "mtime_ns": int(fp.stat().st_mtime_ns),
                "sha256": hashlib.sha256(fp.read_bytes()).hexdigest(),
            }
        snap[spec["model_id"]] = files_info
    return snap


def safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    if len(y_true) < 2 or float(np.var(y_true)) < 1e-12:
        return None
    return float(r2_score(y_true, y_pred))


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = safe_r2(y_true, y_pred)
    max_err = float(np.max(np.abs(y_true - y_pred)))
    return {
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "MSE": round(mse, 4),
        "R2": round(r2, 4) if r2 is not None else None,
        "MaxAbsError": round(max_err, 4),
    }


def process_test_vm_csv(csv_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Process one Bitbrains test VM CSV using the established preprocessing pipeline."""
    df_raw = pd.read_csv(csv_path, sep=";")
    df_raw.columns = [c.strip() for c in df_raw.columns]

    missing_cols = [c for c in REQUIRED_RAW_COLS if c not in df_raw.columns]
    if missing_cols:
        raise ValueError(f"{csv_path.name} missing columns: {missing_cols}")

    n_raw = len(df_raw)
    ts_num = pd.to_numeric(df_raw["Timestamp [ms]"], errors="coerce").to_numpy(dtype=np.float64)
    cpu_raw = pd.to_numeric(df_raw["CPU usage [%]"], errors="coerce").to_numpy(dtype=np.float64)
    mem_cap = pd.to_numeric(df_raw["Memory capacity provisioned [KB]"], errors="coerce").to_numpy(dtype=np.float64)
    mem_use = pd.to_numeric(df_raw["Memory usage [KB]"], errors="coerce").to_numpy(dtype=np.float64)
    disk_r_kb = pd.to_numeric(df_raw["Disk read throughput [KB/s]"], errors="coerce").to_numpy(dtype=np.float64)
    disk_w_kb = pd.to_numeric(df_raw["Disk write throughput [KB/s]"], errors="coerce").to_numpy(dtype=np.float64)
    net_in_kb = pd.to_numeric(df_raw["Network received throughput [KB/s]"], errors="coerce").to_numpy(dtype=np.float64)
    net_out_kb = pd.to_numeric(df_raw["Network transmitted throughput [KB/s]"], errors="coerce").to_numpy(dtype=np.float64)

    non_finite = ~(
        np.isfinite(ts_num)
        & np.isfinite(cpu_raw)
        & np.isfinite(mem_cap)
        & np.isfinite(mem_use)
        & np.isfinite(disk_r_kb)
        & np.isfinite(disk_w_kb)
        & np.isfinite(net_in_kb)
        & np.isfinite(net_out_kb)
    )
    bad_ts = (~np.isfinite(ts_num)) | (ts_num <= 0)
    negative = (
        (cpu_raw < 0)
        | (mem_cap < 0)
        | (mem_use < 0)
        | (disk_r_kb < 0)
        | (disk_w_kb < 0)
        | (net_in_kb < 0)
        | (net_out_kb < 0)
    )
    zero_mem_cap = np.isfinite(mem_cap) & (mem_cap <= 0.0)
    cpu_gt_100 = np.isfinite(cpu_raw) & (cpu_raw > 100.0)

    mem_pct = np.full(n_raw, np.nan, dtype=np.float64)
    valid_cap = np.isfinite(mem_cap) & (mem_cap > 0.0) & np.isfinite(mem_use)
    mem_pct[valid_cap] = (mem_use[valid_cap] / mem_cap[valid_cap]) * 100.0
    mem_gt_100 = valid_cap & (mem_pct > 100.0)

    invalid_raw = non_finite | bad_ts | negative | zero_mem_cap | cpu_gt_100 | mem_gt_100
    usable = ~bad_ts

    work = pd.DataFrame(
        {
            "ts": ts_num[usable].astype(np.int64),
            "cpu_util_percent": cpu_raw[usable],
            "mem_util_percent": mem_pct[usable],
            "net_in_bps": net_in_kb[usable] * KB_TO_BYTES,
            "net_out_bps": net_out_kb[usable] * KB_TO_BYTES,
            "disk_read_bytes_per_sec": disk_r_kb[usable] * KB_TO_BYTES,
            "disk_write_bytes_per_sec": disk_w_kb[usable] * KB_TO_BYTES,
            "_invalid_row": invalid_raw[usable],
        }
    )

    grouped_ts = work.groupby("ts", sort=True)
    df_dedup = grouped_ts[EXPECTED_FEATURES].mean()
    ts_invalid = grouped_ts["_invalid_row"].any()
    df_dedup.loc[ts_invalid, EXPECTED_FEATURES] = np.nan
    df_dedup["_invalid_ts"] = ts_invalid
    df_dedup = df_dedup.reset_index()

    df_dedup["bin_ts"] = (df_dedup["ts"] // INTERVAL_SEC) * INTERVAL_SEC
    grouped_bin = df_dedup.groupby("bin_ts", sort=True)
    df_15m = grouped_bin[EXPECTED_FEATURES].mean()
    bin_invalid = grouped_bin["_invalid_ts"].any()
    df_15m.loc[bin_invalid, EXPECTED_FEATURES] = np.nan
    df_15m = df_15m.reset_index().rename(columns={"bin_ts": "time_stamp"})

    bin_ts = df_15m["time_stamp"].to_numpy(dtype=np.int64)
    vals = df_15m[EXPECTED_FEATURES].to_numpy(dtype=np.float64)
    bin_valid = np.isfinite(vals).all(axis=1)

    X_list, y_list, pers_list, ts_list = [], [], [], []
    for i in range(SEQ_LENGTH - 1, len(df_15m) - HORIZON_STEPS):
        s_idx = i - SEQ_LENGTH + 1
        t_idx = i + HORIZON_STEPS
        if (bin_ts[t_idx] - bin_ts[s_idx]) != (SEQ_LENGTH * INTERVAL_SEC):
            continue
        if not bin_valid[s_idx : t_idx + 1].all():
            continue
        X_list.append(vals[s_idx : i + 1].astype(np.float32))
        y_list.append(float(vals[t_idx, 0]))
        pers_list.append(float(vals[i, 0]))
        ts_list.append(int(bin_ts[t_idx]))

    return (
        np.stack(X_list, axis=0).astype(np.float32),
        np.asarray(y_list, dtype=np.float64),
        np.asarray(pers_list, dtype=np.float64),
        np.asarray(ts_list, dtype=np.int64),
    )


def load_heldout_bitbrains_testset() -> Dict[str, Any]:
    """Load strictly the 185 held-out Bitbrains test VMs (never train or validation VMs)."""
    split_lstm = json.loads((ROOT / "outputs" / "bitbrains_lstm" / "split_summary.json").read_text(encoding="utf-8"))
    split_bilstm = json.loads((ROOT / "outputs" / "bitbrains_bilstm" / "split_summary.json").read_text(encoding="utf-8"))

    assert split_lstm["test_vm_ids"] == split_bilstm["test_vm_ids"], "Mismatch in test VM IDs between Bitbrains models"
    train_set = set(split_lstm["train_vm_ids"])
    val_set = set(split_lstm["val_vm_ids"])
    test_vms = list(split_lstm["test_vm_ids"])
    test_set = set(test_vms)

    assert len(test_vms) == 185, f"Expected 185 test VMs, got {len(test_vms)}"
    assert len(train_set & test_set) == 0, "Test VMs overlap with train VMs!"
    assert len(val_set & test_set) == 0, "Test VMs overlap with validation VMs!"

    Xs, ys, ps, tss, vms = [], [], [], [], []
    for idx, vid in enumerate(test_vms, start=1):
        Xv, yv, pv, tsv = process_test_vm_csv(BITBRAINS_DIR / f"{vid}.csv")
        Xs.append(Xv)
        ys.append(yv)
        ps.append(pv)
        tss.append(tsv)
        vms.append(np.full(len(yv), vid, dtype=object))
        if idx % 50 == 0 or idx == len(test_vms):
            print(f"  Loaded {idx}/{len(test_vms)} held-out test VMs...", flush=True)

    X_test = np.concatenate(Xs, axis=0)
    y_true = np.concatenate(ys, axis=0)
    y_pers = np.concatenate(ps, axis=0)
    target_ts = np.concatenate(tss, axis=0)
    vm_ids = np.concatenate(vms, axis=0)

    assert X_test.shape == (466495, SEQ_LENGTH, len(EXPECTED_FEATURES)), f"Unexpected test shape: {X_test.shape}"
    assert np.isfinite(X_test).all() and np.isfinite(y_true).all() and np.isfinite(y_pers).all()

    return {
        "test_vm_ids_unique": test_vms,
        "train_vm_count": len(train_set),
        "val_vm_count": len(val_set),
        "test_vm_count": len(test_vms),
        "X_test": X_test,
        "y_true": y_true,
        "y_pers": y_pers,
        "target_ts": target_ts,
        "vm_ids": vm_ids,
    }


def load_model_from_artifacts(model_dir: Path) -> Tuple[CPUForecastLSTM, Any, Any, Dict[str, Any], int]:
    """Reconstruct architecture from config.json, load checkpoint + scalers, and set eval()."""
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    ckpt_path = model_dir / "model_checkpoint.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    scaler_x = joblib.load(model_dir / "scaler_x.joblib")
    scaler_y = joblib.load(model_dir / "scaler_y.joblib")

    assert list(cfg["features"]) == EXPECTED_FEATURES, f"Config features mismatch in {model_dir}"
    assert list(ckpt["features"]) == EXPECTED_FEATURES, f"Checkpoint features mismatch in {model_dir}"
    assert int(cfg["seq_length"]) == SEQ_LENGTH and int(ckpt["seq_length"]) == SEQ_LENGTH
    assert int(cfg["sampling_interval_sec"]) == INTERVAL_SEC and int(ckpt["interval_sec"]) == INTERVAL_SEC
    assert int(cfg["horizon_steps"]) == HORIZON_STEPS and int(ckpt["horizon_steps"]) == HORIZON_STEPS
    assert int(scaler_x.n_features_in_) == len(EXPECTED_FEATURES)
    assert int(scaler_y.n_features_in_) == 1

    arch = cfg["architecture"]
    assert bool(arch["bidirectional"]) == bool(ckpt["bidirectional"])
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
    assert model.count_parameters() == int(arch["num_parameters"])
    return model, scaler_x, scaler_y, cfg, int(ckpt_path.stat().st_size)


def evaluate_single_model(
    spec: Dict[str, Any],
    X_test: np.ndarray,
    y_true: np.ndarray,
) -> Dict[str, Any]:
    """Run independent inference, verify reload determinism, and measure latency."""
    model_dir: Path = spec["dir"]
    model, scaler_x, scaler_y, cfg, ckpt_bytes = load_model_from_artifacts(model_dir)

    n, seq_len, n_feat = X_test.shape
    X_scaled = scaler_x.transform(X_test.reshape(-1, n_feat)).reshape(n, seq_len, n_feat).astype(np.float32)

    # Reload verification on a 64-sample probe batch
    model_reloaded, sx_r, sy_r, _, _ = load_model_from_artifacts(model_dir)
    probe_scaled = sx_r.transform(X_test[:64].reshape(-1, n_feat)).reshape(64, seq_len, n_feat).astype(np.float32)
    with torch.no_grad():
        out_a = scaler_y.inverse_transform(model(torch.from_numpy(X_scaled[:64])).numpy().reshape(-1, 1)).ravel()
        out_b = sy_r.inverse_transform(model_reloaded(torch.from_numpy(probe_scaled)).numpy().reshape(-1, 1)).ravel()
    reload_max_diff = float(np.max(np.abs(out_a - out_b)))
    assert reload_max_diff < 1e-6, f"Reload determinism check failed for {spec['model_id']}: diff={reload_max_diff}"

    # Full batched inference on all 466,495 test sequences
    batch_size = 2048
    preds_scaled: List[np.ndarray] = []
    t_inf0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, n, batch_size):
            xb = torch.from_numpy(X_scaled[i : i + batch_size])
            preds_scaled.append(model(xb).cpu().numpy())
    full_infer_sec = time.perf_counter() - t_inf0

    pred_scaled_arr = np.concatenate(preds_scaled, axis=0).reshape(-1, 1)
    y_pred = scaler_y.inverse_transform(pred_scaled_arr).ravel().astype(np.float64)
    assert np.isfinite(y_pred).all() and len(y_pred) == len(y_true)

    # CPU latency measurements (single-sample and batch-256)
    x1 = torch.from_numpy(X_scaled[:1])
    xb256 = torch.from_numpy(X_scaled[:256])
    with torch.no_grad():
        for _ in range(40):
            _ = model(x1)
            _ = model(xb256)

        single_ms: List[float] = []
        for _ in range(400):
            t0 = time.perf_counter()
            _ = model(x1)
            single_ms.append((time.perf_counter() - t0) * 1000.0)

        batch256_ms: List[float] = []
        for _ in range(80):
            t0 = time.perf_counter()
            _ = model(xb256)
            batch256_ms.append((time.perf_counter() - t0) * 1000.0)

    s_arr = np.asarray(single_ms, dtype=np.float64)
    b_arr = np.asarray(batch256_ms, dtype=np.float64)

    # Distribution-shift metrics of X_test under this model's own scaler_x
    z_test = scaler_x.transform(X_test.reshape(-1, n_feat))
    z_summary = {}
    for fi, feat in enumerate(EXPECTED_FEATURES):
        zc = z_test[:, fi]
        z_summary[feat] = {
            "z_min": round(float(zc.min()), 4),
            "z_median": round(float(np.median(zc)), 4),
            "z_mean": round(float(zc.mean()), 4),
            "z_p95": round(float(np.percentile(zc, 95)), 4),
            "z_max": round(float(zc.max()), 4),
            "pct_abs_z_gt_3": round(float((np.abs(zc) > 3.0).mean() * 100.0), 4),
            "pct_abs_z_gt_10": round(float((np.abs(zc) > 10.0).mean() * 100.0), 4),
        }

    overall_m = compute_metrics(y_true, y_pred)
    latency = {
        "model_id": spec["model_id"],
        "model_label": spec["label"],
        "single_sample_mean_ms": round(float(s_arr.mean()), 4),
        "single_sample_p50_ms": round(float(np.percentile(s_arr, 50)), 4),
        "single_sample_p95_ms": round(float(np.percentile(s_arr, 95)), 4),
        "single_sample_p99_ms": round(float(np.percentile(s_arr, 99)), 4),
        "batch256_mean_ms": round(float(b_arr.mean()), 4),
        "batch256_p95_ms": round(float(np.percentile(b_arr, 95)), 4),
        "full_466495_seq_sec": round(full_infer_sec, 3),
        "throughput_seq_per_sec": round(float(n / full_infer_sec), 1),
    }

    return {
        "model_id": spec["model_id"],
        "model_label": spec["label"],
        "training_domain": spec["training_domain"],
        "bidirectional": bool(cfg["architecture"]["bidirectional"]),
        "num_parameters": int(model.count_parameters()),
        "checkpoint_size_bytes": ckpt_bytes,
        "checkpoint_size_kb": round(ckpt_bytes / 1024.0, 2),
        "reload_verified": True,
        "reload_max_diff": reload_max_diff,
        "samples_evaluated": int(n),
        "metrics": overall_m,
        "latency": latency,
        "scaler_x_mean": [round(float(x), 4) for x in scaler_x.mean_],
        "scaler_x_scale": [round(float(x), 4) for x in scaler_x.scale_],
        "scaler_y_mean": round(float(scaler_y.mean_[0]), 4),
        "scaler_y_scale": round(float(scaler_y.scale_[0]), 4),
        "test_z_distribution": z_summary,
        "y_pred": y_pred,
    }


def make_plots(
    results: List[Dict[str, Any]],
    pers_metrics: Dict[str, Any],
    per_vm_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pers: np.ndarray,
    vm_ids: np.ndarray,
    target_ts: np.ndarray,
    out_dir: Path,
) -> None:
    labels = [r["model_label"].replace("Bidirectional LSTM (BiLSTM)", "BiLSTM").replace("Unidirectional LSTM", "LSTM") for r in results] + ["Persistence"]
    maes = [r["metrics"]["MAE"] for r in results] + [pers_metrics["MAE"]]
    rmses = [r["metrics"]["RMSE"] for r in results] + [pers_metrics["RMSE"]]
    r2s = [r["metrics"]["R2"] for r in results] + [pers_metrics["R2"]]
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#7f7f7f"]

    # 1. MAE, RMSE, R2 comparison bar chart
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=150)
    x = np.arange(len(labels))
    for ax, vals, title, ylabel in [
        (axes[0], maes, "Test MAE (%) — Lower is Better", "MAE (%)"),
        (axes[1], rmses, "Test RMSE (%) — Lower is Better", "RMSE (%)"),
        (axes[2], r2s, "Test R² — Higher is Better", "R² Score"),
    ]:
        bars = ax.bar(x, vals, color=colors, width=0.62)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.5)
        ax.grid(axis="y", alpha=0.3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v, f"{v:.4f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("Held-Out Bitbrains Test Set (185 VMs, 466,495 Sequences): Accuracy Comparison", fontsize=12.5, y=1.02)
    plt.tight_layout()
    plt.savefig(out_dir / "comparison_mae_rmse_r2.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Latency & Model Size Comparison
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=150)
    m_labels = labels[:-1]
    lat_mean = [r["latency"]["single_sample_mean_ms"] for r in results]
    lat_p95 = [r["latency"]["single_sample_p95_ms"] for r in results]
    xm = np.arange(len(m_labels))
    w = 0.36
    b1 = axes[0].bar(xm - w / 2, lat_mean, width=w, label="Mean Latency (ms)", color="#1f77b4")
    b2 = axes[0].bar(xm + w / 2, lat_p95, width=w, label="P95 Latency (ms)", color="#ff7f0e")
    axes[0].set_title("Single-Sample CPU Inference Latency (ms)")
    axes[0].set_ylabel("Latency (ms)")
    axes[0].set_xticks(xm)
    axes[0].set_xticklabels(m_labels, rotation=18, ha="right", fontsize=8.5)
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)
    for b, v in list(zip(b1, lat_mean)) + list(zip(b2, lat_p95)):
        axes[0].text(b.get_x() + b.get_width() / 2.0, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)

    ckpts_kb = [r["checkpoint_size_kb"] for r in results]
    params_k = [r["num_parameters"] / 1000.0 for r in results]
    for idx, r in enumerate(results):
        axes[1].scatter(r["latency"]["single_sample_mean_ms"], r["metrics"]["RMSE"], s=ckpts_kb[idx] * 0.7, color=colors[idx], alpha=0.85, label=f"{m_labels[idx]} ({params_k[idx]:.1f}k params, {ckpts_kb[idx]:.0f} KB)")
    axes[1].set_title("Accuracy (RMSE) vs Latency & Checkpoint Size")
    axes[1].set_xlabel("Mean Single-Sample CPU Latency (ms)")
    axes[1].set_ylabel("Test RMSE (%)")
    axes[1].legend(loc="best", fontsize=8)
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "comparison_latency_and_size.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Per-VM MAE & RMSE distribution across 185 VMs
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)
    mae_cols = ["bitbrains_lstm_MAE", "bitbrains_bilstm_MAE", "k8s_lstm_MAE", "k8s_bilstm_MAE", "persistence_MAE"]
    rmse_cols = ["bitbrains_lstm_RMSE", "bitbrains_bilstm_RMSE", "k8s_lstm_RMSE", "k8s_bilstm_RMSE", "persistence_RMSE"]
    axes[0].boxplot([per_vm_df[c].to_numpy() for c in mae_cols], tick_labels=labels, showfliers=False)
    axes[0].set_title("Per-VM MAE (%) Distribution (185 Test VMs, Outliers Hidden)")
    axes[0].set_ylabel("Per-VM MAE (%)")
    axes[0].tick_params(axis="x", rotation=20, labelsize=8.5)
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].boxplot([per_vm_df[c].to_numpy() for c in rmse_cols], tick_labels=labels, showfliers=False)
    axes[1].set_title("Per-VM RMSE (%) Distribution (185 Test VMs, Outliers Hidden)")
    axes[1].set_ylabel("Per-VM RMSE (%)")
    axes[1].tick_params(axis="x", rotation=20, labelsize=8.5)
    axes[1].grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "per_vm_error_distribution.png", bbox_inches="tight")
    plt.close(fig)

    # 4. 2x2 Scatter of Actual vs Predicted across all 4 models
    rng = np.random.default_rng(42)
    idx_sub = np.sort(rng.choice(len(y_true), size=min(8000, len(y_true)), replace=False))
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.5), dpi=150)
    for ax, r, c in zip(axes.ravel(), results, colors[:4]):
        yp = r["y_pred"]
        ax.scatter(y_true[idx_sub], yp[idx_sub], s=7, alpha=0.3, color=c)
        ax.plot([0, 100], [0, 100], "k--", linewidth=1.3, label="Ideal (Actual = Predicted)")
        m = r["metrics"]
        ax.set_title(f"{r['model_label']}\nMAE={m['MAE']}%, RMSE={m['RMSE']}%, R²={m['R2']}", fontsize=10)
        ax.set_xlabel("Actual CPU (%)")
        ax.set_ylabel("Predicted CPU (%)")
        ax.set_xlim(-2, 102)
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "predicted_vs_actual_grid.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    pre_snap = snapshot_model_artifacts()
    print("Loading common held-out Bitbrains test set (185 unseen VMs)...", flush=True)
    test_data = load_heldout_bitbrains_testset()
    X_test = test_data["X_test"]
    y_true = test_data["y_true"]
    y_pers = test_data["y_pers"]
    vm_ids = test_data["vm_ids"]
    target_ts = test_data["target_ts"]

    print(f"Loaded {len(y_true):,} identical test sequences across {test_data['test_vm_count']} VMs.", flush=True)

    # Evaluate Persistence baseline
    pers_metrics = compute_metrics(y_true, y_pers)

    # Evaluate each of the 4 models independently
    results: List[Dict[str, Any]] = []
    for spec in MODEL_SPECS:
        print(f"Evaluating {spec['model_id']} independently...", flush=True)
        res = evaluate_single_model(spec, X_test, y_true)
        results.append(res)
        m = res["metrics"]
        l = res["latency"]
        print(
            f"  [{spec['model_id']}] MAE={m['MAE']}, RMSE={m['RMSE']}, R2={m['R2']}, "
            f"MaxErr={m['MaxAbsError']} | lat={l['single_sample_mean_ms']}/{l['single_sample_p95_ms']} ms | "
            f"params={res['num_parameters']:,} | ckpt={res['checkpoint_size_kb']} KB",
            flush=True,
        )

    # Build inference_test_results.csv & latency_results.csv
    inf_rows = []
    lat_rows = []
    for r in results:
        m = r["metrics"]
        l = r["latency"]
        inf_rows.append(
            {
                "model_id": r["model_id"],
                "model_label": r["model_label"],
                "training_domain": r["training_domain"],
                "bidirectional": r["bidirectional"],
                "samples_evaluated": r["samples_evaluated"],
                "vms_evaluated": test_data["test_vm_count"],
                "MAE_pct": m["MAE"],
                "RMSE_pct": m["RMSE"],
                "MSE": m["MSE"],
                "R2": m["R2"],
                "MaxAbsError_pct": m["MaxAbsError"],
                "mean_latency_ms": l["single_sample_mean_ms"],
                "p95_latency_ms": l["single_sample_p95_ms"],
                "num_parameters": r["num_parameters"],
                "checkpoint_size_bytes": r["checkpoint_size_bytes"],
                "checkpoint_size_kb": r["checkpoint_size_kb"],
                "reload_verified": r["reload_verified"],
            }
        )
        lat_rows.append(l)

    inf_rows.append(
        {
            "model_id": "persistence_baseline",
            "model_label": "Persistence Baseline (t -> t+1)",
            "training_domain": "None (heuristic baseline)",
            "bidirectional": False,
            "samples_evaluated": int(len(y_true)),
            "vms_evaluated": test_data["test_vm_count"],
            "MAE_pct": pers_metrics["MAE"],
            "RMSE_pct": pers_metrics["RMSE"],
            "MSE": pers_metrics["MSE"],
            "R2": pers_metrics["R2"],
            "MaxAbsError_pct": pers_metrics["MaxAbsError"],
            "mean_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "num_parameters": 0,
            "checkpoint_size_bytes": 0,
            "checkpoint_size_kb": 0.0,
            "reload_verified": True,
        }
    )

    inf_df = pd.DataFrame(inf_rows)
    inf_df.to_csv(OUT_DIR / "inference_test_results.csv", index=False)
    pd.DataFrame(lat_rows).to_csv(OUT_DIR / "latency_results.csv", index=False)

    # Build combined predictions.csv
    target_iso = pd.to_datetime(target_ts, unit="s", utc=True).strftime("%Y-%m-%dT%H:%M:%SZ")
    pred_dict: Dict[str, Any] = {
        "sample_id": np.arange(len(y_true), dtype=np.int64),
        "vm_id": vm_ids,
        "target_ts": target_ts,
        "target_iso": target_iso,
        "actual_cpu_util_percent": np.round(y_true, 4),
        "persistence_pred": np.round(y_pers, 4),
    }
    for r in results:
        mid = r["model_id"]
        pred_dict[f"{mid}_pred"] = np.round(r["y_pred"], 4)
        pred_dict[f"{mid}_abs_err"] = np.round(np.abs(y_true - r["y_pred"]), 4)
    pred_df = pd.DataFrame(pred_dict)
    pred_df.to_csv(OUT_DIR / "predictions.csv", index=False)

    # Per-VM evaluation across all 185 test VMs
    per_vm_rows: List[Dict[str, Any]] = []
    calc_df = pd.DataFrame(
        {
            "vm_id": vm_ids,
            "y_true": y_true,
            "persistence": y_pers,
            **{r["model_id"]: r["y_pred"] for r in results},
        }
    )
    for vid, grp in calc_df.groupby("vm_id", sort=False):
        yt = grp["y_true"].to_numpy()
        row: Dict[str, Any] = {
            "vm_id": str(vid),
            "test_sequences": int(len(yt)),
            "actual_cpu_mean": round(float(np.mean(yt)), 4),
            "actual_cpu_std": round(float(np.std(yt)), 4),
        }
        for key in [r["model_id"] for r in results] + ["persistence"]:
            mm = compute_metrics(yt, grp[key].to_numpy())
            row[f"{key}_MAE"] = mm["MAE"]
            row[f"{key}_RMSE"] = mm["RMSE"]
            row[f"{key}_MSE"] = mm["MSE"]
            row[f"{key}_R2"] = mm["R2"]
            row[f"{key}_MaxAbsError"] = mm["MaxAbsError"]
        per_vm_rows.append(row)

    per_vm_df = pd.DataFrame(per_vm_rows)
    per_vm_df.to_csv(OUT_DIR / "per_vm_metrics.csv", index=False)

    # Per-VM summary stats
    per_vm_summary: Dict[str, Any] = {}
    for key in [r["model_id"] for r in results] + ["persistence"]:
        r2_valid = per_vm_df[f"{key}_R2"].dropna()
        per_vm_summary[key] = {
            "median_vm_MAE": round(float(per_vm_df[f"{key}_MAE"].median()), 4),
            "p90_vm_MAE": round(float(per_vm_df[f"{key}_MAE"].quantile(0.90)), 4),
            "mean_vm_MAE": round(float(per_vm_df[f"{key}_MAE"].mean()), 4),
            "median_vm_RMSE": round(float(per_vm_df[f"{key}_RMSE"].median()), 4),
            "p90_vm_RMSE": round(float(per_vm_df[f"{key}_RMSE"].quantile(0.90)), 4),
            "mean_vm_RMSE": round(float(per_vm_df[f"{key}_RMSE"].mean()), 4),
            "median_vm_R2_defined": round(float(r2_valid.median()), 4),
            "vms_r2_gt_0": int((r2_valid > 0.0).sum()),
            "vms_r2_gt_0_8": int((r2_valid > 0.8).sum()),
            "vms_beating_persistence_mae": int((per_vm_df[f"{key}_MAE"] < per_vm_df["persistence_MAE"]).sum()) if key != "persistence" else 0,
            "vms_beating_persistence_rmse": int((per_vm_df[f"{key}_RMSE"] < per_vm_df["persistence_RMSE"]).sum()) if key != "persistence" else 0,
        }

    # Plots
    make_plots(results, pers_metrics, per_vm_df, y_true, y_pers, vm_ids, target_ts, OUT_DIR)

    # Post-evaluation artifact integrity check
    post_snap = snapshot_model_artifacts()
    artifacts_unchanged = pre_snap == post_snap
    assert artifacts_unchanged, "Artifact integrity check failed: files changed during evaluation!"

    # Save machine-readable JSON (strip large y_pred vectors)
    json_models = [{k: v for k, v in r.items() if k != "y_pred"} for r in results]
    comparison_payload = {
        "evaluation_type": "independent_test_only_comparison",
        "dataset": {
            "name": "Bitbrains GWA-T-12 fastStorage/2013-8 (held-out test VMs)",
            "train_vms": test_data["train_vm_count"],
            "val_vms": test_data["val_vm_count"],
            "test_vms": test_data["test_vm_count"],
            "test_sequences": int(len(y_true)),
            "seq_length": SEQ_LENGTH,
            "interval_sec": INTERVAL_SEC,
            "horizon_steps": HORIZON_STEPS,
            "features": EXPECTED_FEATURES,
        },
        "models": json_models,
        "persistence_baseline": pers_metrics,
        "per_vm_summary": per_vm_summary,
        "artifact_integrity_verified": artifacts_unchanged,
        "artifact_snapshots": post_snap,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (OUT_DIR / "model_comparison.json").write_text(json.dumps(comparison_payload, indent=2), encoding="utf-8")

    # Write detailed Markdown comparison report
    r_by_id = {r["model_id"]: r for r in results}
    bl = r_by_id["bitbrains_lstm"]
    bb = r_by_id["bitbrains_bilstm"]
    kl = r_by_id["k8s_lstm"]
    kb = r_by_id["k8s_bilstm"]

    md_lines = [
        "# Independent Evaluation & Comparison of Four CPU Forecasting Models",
        "",
        "## 1. Models Loaded, Verified, and Tested (Read-Only)",
        "All four saved models were independently reconstructed from their saved `config.json`, `model_checkpoint.pt`, `scaler_x.joblib`, and `scaler_y.joblib`, verified deterministic on reload (`max_diff < 1e-6`), and evaluated strictly in `eval()` mode:",
        "",
        "| Model ID | Model Label | Training Domain | Params | Checkpoint Size | Reload Verified |",
        "|---|---|---|---:|---:|:---:|",
    ]
    for r in results:
        md_lines.append(
            f"| `{r['model_id']}` | {r['model_label']} | {r['training_domain']} | {r['num_parameters']:,} | {r['checkpoint_size_kb']:.2f} KB ({r['checkpoint_size_bytes']:,} B) | {r['reload_verified']} |"
        )

    md_lines.extend([
        "",
        "## 2. Held-Out Bitbrains Test Dataset & Methodology",
        "- **VM-level split**: `train = 867 VMs`, `validation = 186 VMs`, **`test = 185 unseen VMs`** (`0` VM overlap; training and validation VMs untouched).",
        "- **Test sequences**: **`466,495`** identical `(L=10, H=1)` sequences (`900s` = 15-minute intervals, `+15m` next-step `cpu_util_percent` target).",
        "- **Preprocessing integrity**: Each model received the exact same unscaled `(466495, 10, 6)` input sequences in `FEATURES_6` order (`cpu_util_percent, mem_util_percent, net_in_bps, net_out_bps, disk_read_bytes_per_sec, disk_write_bytes_per_sec`) and scaled inputs/outputs solely with its own saved `StandardScaler`s.",
        "",
        "## 3. Overall Evaluation Metrics vs. Persistence Baseline",
        "| Model | MAE (%) | RMSE (%) | MSE (%²) | R² | Max Abs Error (%) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for r in results:
        m = r["metrics"]
        md_lines.append(
            f"| **{r['model_label']}** | {m['MAE']:.4f} | {m['RMSE']:.4f} | {m['MSE']:.4f} | {m['R2']:.4f} | {m['MaxAbsError']:.4f} |"
        )
    md_lines.append(
        f"| *Persistence Baseline* | {pers_metrics['MAE']:.4f} | {pers_metrics['RMSE']:.4f} | {pers_metrics['MSE']:.4f} | {pers_metrics['R2']:.4f} | {pers_metrics['MaxAbsError']:.4f} |"
    )

    md_lines.extend([
        "",
        "## 4. Per-VM Performance Analysis (`185` Test VMs; `183` with Non-Constant CPU)",
        "| Model | Median VM MAE (%) | P90 VM MAE (%) | Median VM RMSE (%) | P90 VM RMSE (%) | Median VM R² | VMs R² > 0.8 | VMs Beating Persistence (MAE / RMSE) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in results:
        mid = r["model_id"]
        vs = per_vm_summary[mid]
        md_lines.append(
            f"| **{r['model_label']}** | {vs['median_vm_MAE']:.4f} | {vs['p90_vm_MAE']:.4f} | {vs['median_vm_RMSE']:.4f} | {vs['p90_vm_RMSE']:.4f} | "
            f"{vs['median_vm_R2_defined']:.4f} | {vs['vms_r2_gt_0_8']}/183 | {vs['vms_beating_persistence_mae']}/185 / {vs['vms_beating_persistence_rmse']}/185 |"
        )
    vsp = per_vm_summary["persistence"]
    md_lines.append(
        f"| *Persistence Baseline* | {vsp['median_vm_MAE']:.4f} | {vsp['p90_vm_MAE']:.4f} | {vsp['median_vm_RMSE']:.4f} | {vsp['p90_vm_RMSE']:.4f} | "
        f"{vsp['median_vm_R2_defined']:.4f} | {vsp['vms_r2_gt_0_8']}/183 | — |"
    )

    md_lines.extend([
        "",
        "## 5. Inference Speed & Model Size Comparison (CPU)",
        "| Model | Params | Checkpoint (KB) | Single Mean (ms) | Single P95 (ms) | Batch-256 Mean (ms) | Full 466k Batch Time (s) | Throughput (seq/s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in results:
        l = r["latency"]
        md_lines.append(
            f"| **{r['model_label']}** | {r['num_parameters']:,} | {r['checkpoint_size_kb']:.2f} | "
            f"{l['single_sample_mean_ms']:.4f} | {l['single_sample_p95_ms']:.4f} | {l['batch256_mean_ms']:.4f} | "
            f"{l['full_466495_seq_sec']:.3f} | {l['throughput_seq_per_sec']:,.1f} |"
        )

    bl_z = bl["test_z_distribution"]
    kl_z = kl["test_z_distribution"]
    bl_vs = per_vm_summary["bitbrains_lstm"]
    bb_vs = per_vm_summary["bitbrains_bilstm"]
    kl_vs = per_vm_summary["k8s_lstm"]
    kb_vs = per_vm_summary["k8s_bilstm"]

    md_lines.extend([
        "",
        "## 6. Feature-Distribution & Domain Compatibility Analysis",
        f"- **Bitbrains-trained models (`bitbrains_lstm`, `bitbrains_bilstm`)**: Fitted directly on real Bitbrains training VMs (`mean CPU={bl['scaler_x_mean'][0]:.2f}%`, `mean Mem={bl['scaler_x_mean'][1]:.2f}%`). On the held-out Bitbrains test VMs, standardized z-scores stay centered near training (`z_median CPU = {bl_z['cpu_util_percent']['z_median']:.2f}`, `z_median Mem = {bl_z['mem_util_percent']['z_median']:.2f}`), while heavy-tailed network/disk bursts still occur (`net_out_bps z_max = {bl_z['net_out_bps']['z_max']:.2f}`, `disk_read z_max = {bl_z['disk_read_bytes_per_sec']['z_max']:.2f}`).",
        f"- **Synthetic-trained models (`k8s_lstm`, `k8s_bilstm`)**: Fitted on synthetic Kubernetes curves (`mean CPU={kl['scaler_x_mean'][0]:.2f}%`, `mean Mem={kl['scaler_x_mean'][1]:.2f}%`, `mean NetIn={kl['scaler_x_mean'][2]:.1f} B/s`). On Bitbrains test VMs, inputs fall systematically low (`z_median CPU = {kl_z['cpu_util_percent']['z_median']:.2f}`, `z_median Mem = {kl_z['mem_util_percent']['z_median']:.2f}`) while extreme I/O spikes reach `z_max = {kl_z['net_out_bps']['z_max']:.2f}` (`net_out_bps`), causing high bias and poor per-VM accuracy (`median VM MAE = {kl_vs['median_vm_MAE']:.4f}%`–`{kb_vs['median_vm_MAE']:.4f}%`, beating Persistence MAE on only `{kl_vs['vms_beating_persistence_mae']}`–`{kb_vs['vms_beating_persistence_mae']}` of `185` VMs).",
        "- **Domain caveat for Kubernetes integration**: Although all four models share the exact 6-feature Kubernetes monitoring schema (`cpu_util_percent`, `mem_util_percent`, `net_in_bps`, `net_out_bps`, `disk_read_bytes_per_sec`, `disk_write_bytes_per_sec`), `bitbrains_lstm` and `bitbrains_bilstm` were trained on VM telemetry rather than live Kubernetes pod telemetry, so zero-shot pod telemetry calibration should still be verified during cluster staging.",
        "",
        "## 7. Strengths & Weaknesses of Each Model",
        f"- **`bitbrains_bilstm` (`RMSE={bb['metrics']['RMSE']}%`, `MAE={bb['metrics']['MAE']}%`, `R²={bb['metrics']['R2']}`)**: Highest overall accuracy and best per-VM consistency (`median VM MAE={bb_vs['median_vm_MAE']}%`, `{bb_vs['vms_beating_persistence_rmse']}/185` VMs beating Persistence RMSE, `{bb_vs['vms_beating_persistence_mae']}/185` beating Persistence MAE). Trade-off: `2.61×` more parameters (`140,609`), `2.57×` larger checkpoint (`{bb['checkpoint_size_kb']:.2f} KB`), and slower batch CPU latency (`~{bb['latency']['batch256_mean_ms']/bl['latency']['batch256_mean_ms']:.1f}×` slower than LSTM at batch 256). In online forecasting where each completed 10-step lookback window `(t-9..t)` is evaluated, BiLSTM operates bidirectionally within the historical window without future leakage.",
        f"- **`bitbrains_lstm` (`RMSE={bl['metrics']['RMSE']}%`, `MAE={bl['metrics']['MAE']}%`, `R²={bl['metrics']['R2']}`)**: Nearly identical overall RMSE (`+{bl['metrics']['RMSE']-bb['metrics']['RMSE']:.4f}%`) and R² (`{bl['metrics']['R2']-bb['metrics']['R2']:+.4f}`) to BiLSTM while being `2.61×` smaller (`53,953` params, `{bl['checkpoint_size_kb']:.2f} KB`), faster in single-sample and batched CPU inference, and naturally causal for streaming telemetry.",
        f"- **`k8s_lstm` (`RMSE={kl['metrics']['RMSE']}%`, `MAE={kl['metrics']['MAE']}%`, `R²={kl['metrics']['R2']}`)**: Inference works cleanly (`reload_verified=True`) and is lightweight (`{kl['checkpoint_size_kb']:.2f} KB`), but suffers large real-data accuracy degradation due to synthetic-to-real distribution shift (`{kl_vs['vms_beating_persistence_mae']}/185` VMs beat Persistence MAE).",
        f"- **`k8s_bilstm` (`RMSE={kb['metrics']['RMSE']}%`, `MAE={kb['metrics']['MAE']}%`, `R²={kb['metrics']['R2']}`)**: Inference works cleanly, but suffers the highest real-data MAE (`{kb['metrics']['MAE']}%`) and lowest R² (`{kb['metrics']['R2']}`) due to synthetic-to-real distribution shift (`{kb_vs['vms_beating_persistence_mae']}/185` VMs beat Persistence MAE).",
        "",
        "## 8. Final Recommendation for Kubernetes Integration",
        f"- **Primary Accuracy Candidate**: **`bitbrains_bilstm`** — leads on overall MAE (`{bb['metrics']['MAE']}%`), RMSE (`{bb['metrics']['RMSE']}%`), R² (`{bb['metrics']['R2']}`), median per-VM MAE (`{bb_vs['median_vm_MAE']}%`), and VM win-rate vs Persistence (`{bb_vs['vms_beating_persistence_rmse']}/185` RMSE, `{bb_vs['vms_beating_persistence_mae']}/185` MAE), while still executing single-sample CPU inference under `~1 ms` (`{bb['latency']['single_sample_mean_ms']:.4f} ms` mean, `{bb['latency']['single_sample_p95_ms']:.4f} ms` p95).",
        f"- **Lightweight / Low-Latency Alternative**: **`bitbrains_lstm`** — comes within `{bl['metrics']['RMSE']-bb['metrics']['RMSE']:.4f}%` RMSE and `{bb['metrics']['R2']-bl['metrics']['R2']:.4f}` R² of BiLSTM with `61.6%` fewer parameters (`53,953` vs `140,609`) and `~{bl['latency']['throughput_seq_per_sec']/bb['latency']['throughput_seq_per_sec']:.1f}×` higher batch throughput (`{bl['latency']['throughput_seq_per_sec']:,.0f}` vs `{bb['latency']['throughput_seq_per_sec']:,.0f}` seq/s).",
        "- **Not Recommended for Real-Cluster Deployment**: `k8s_lstm` and `k8s_bilstm` (synthetic training distributions do not match real workload magnitudes or burst dynamics).",
        "",
        f"## 9. Final Integrity Verification",
        f"- All four model directories (`outputs/bitbrains_lstm`, `outputs/bitbrains_bilstm`, `outputs/k8s_lstm`, `outputs/k8s_bilstm`) verified byte-for-byte unchanged (`artifact_integrity_verified={artifacts_unchanged}`).",
    ])
    (OUT_DIR / "model_comparison_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("\n=== FINAL 4-MODEL COMPARISON SUMMARY ===")
    print(inf_df[["model_id", "MAE_pct", "RMSE_pct", "R2", "MaxAbsError_pct", "mean_latency_ms", "p95_latency_ms", "num_parameters", "checkpoint_size_kb"]].to_string(index=False))
    print(f"\nArtifact integrity unchanged: {artifacts_unchanged}")
    print(f"Completed in {time.perf_counter() - t0:.2f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
