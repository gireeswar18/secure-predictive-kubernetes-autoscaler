"""Controlled comparison: Unidirectional LSTM vs Bidirectional LSTM (BiLSTM)
trained and evaluated on real Bitbrains GWA-T-12 (`fastStorage/2013-8/`) VM traces.

Notice:
- Trained strictly on real Bitbrains VM workload traces (NOT Kubernetes cluster telemetry;
  models are trained for cross-trace CPU forecasting research without claiming Kubernetes-specific validation).
- Split strictly by VM identity (70% train VMs / 15% validation VMs / 15% test VMs) with zero VM overlap.
- StandardScalers (`scaler_x`, `scaler_y`) are fitted strictly on training VMs only.
- Both models use identical data splits, scalers, hyperparameters, optimizer, scheduler,
  and early-stopping criteria; the ONLY architectural difference is `bidirectional=False` vs `True`.
- Existing synthetic-trained models (`outputs/k8s_*`) and `synthetic_k8s/` are never modified.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn


FEATURES_6: List[str] = [
    "cpu_util_percent",
    "mem_util_percent",
    "net_in_bps",
    "net_out_bps",
    "disk_read_bytes_per_sec",
    "disk_write_bytes_per_sec",
]
TARGET_FEATURE = "cpu_util_percent"
INTERVAL_SEC = 900
SEQ_LENGTH = 10
HORIZON_STEPS = 1
KB_TO_BYTES = 1024.0

TRAIN_VM_FRAC = 0.70
VAL_VM_FRAC = 0.15

HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.15
HEAD_HIDDEN = 32
BATCH_SIZE = 2048
MAX_EPOCHS = 15
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
PATIENCE = 4
LR_PATIENCE = 2
GRAD_CLIP = 1.0
SEED = 42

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


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class BitbrainsCPULSTM(nn.Module):
    """Unified CPU forecasting architecture parameterized strictly by `bidirectional`."""

    def __init__(
        self,
        bidirectional: bool,
        input_size: int = len(FEATURES_6),
        hidden_size: int = HIDDEN_SIZE,
        num_layers: int = NUM_LAYERS,
        dropout: float = DROPOUT,
        head_hidden: int = HEAD_HIDDEN,
    ) -> None:
        super().__init__()
        self.bidirectional = bidirectional
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout_rate = dropout
        self.head_hidden = head_hidden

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


def safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    if len(y_true) < 2 or float(np.var(y_true)) < 1e-12:
        return None
    return float(r2_score(y_true, y_pred))


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = safe_r2(y_true, y_pred)
    max_err = float(np.max(np.abs(y_true - y_pred)))
    return {
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4) if r2 is not None else None,
        "MSE": round(mse, 4),
        "MaxAbsError": round(max_err, 4),
    }


def process_single_vm_csv(
    csv_path: Path,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, int]]:
    """Process one Bitbrains VM CSV into contiguous valid (L=10, H=1) sequences."""
    df_raw = pd.read_csv(csv_path, sep=";")
    df_raw.columns = [c.strip() for c in df_raw.columns]

    missing_cols = [c for c in REQUIRED_RAW_COLS if c not in df_raw.columns]
    if missing_cols:
        raise ValueError(f"{csv_path.name} missing required columns: {missing_cols}")

    n_raw = len(df_raw)
    ts_num = pd.to_numeric(df_raw["Timestamp [ms]"], errors="coerce").to_numpy(dtype=np.float64)
    cpu_raw = pd.to_numeric(df_raw["CPU usage [%]"], errors="coerce").to_numpy(dtype=np.float64)
    mem_cap = pd.to_numeric(df_raw["Memory capacity provisioned [KB]"], errors="coerce").to_numpy(dtype=np.float64)
    mem_use = pd.to_numeric(df_raw["Memory usage [KB]"], errors="coerce").to_numpy(dtype=np.float64)
    disk_r_kb = pd.to_numeric(df_raw["Disk read throughput [KB/s]"], errors="coerce").to_numpy(dtype=np.float64)
    disk_w_kb = pd.to_numeric(df_raw["Disk write throughput [KB/s]"], errors="coerce").to_numpy(dtype=np.float64)
    net_in_kb = pd.to_numeric(df_raw["Network received throughput [KB/s]"], errors="coerce").to_numpy(dtype=np.float64)
    net_out_kb = pd.to_numeric(df_raw["Network transmitted throughput [KB/s]"], errors="coerce").to_numpy(dtype=np.float64)

    non_finite_mask = ~(
        np.isfinite(ts_num)
        & np.isfinite(cpu_raw)
        & np.isfinite(mem_cap)
        & np.isfinite(mem_use)
        & np.isfinite(disk_r_kb)
        & np.isfinite(disk_w_kb)
        & np.isfinite(net_in_kb)
        & np.isfinite(net_out_kb)
    )
    bad_ts_mask = (~np.isfinite(ts_num)) | (ts_num <= 0)
    negative_mask = (
        (cpu_raw < 0)
        | (mem_cap < 0)
        | (mem_use < 0)
        | (disk_r_kb < 0)
        | (disk_w_kb < 0)
        | (net_in_kb < 0)
        | (net_out_kb < 0)
    )
    zero_or_neg_mem_cap_mask = np.isfinite(mem_cap) & (mem_cap <= 0.0)
    cpu_gt_100_mask = np.isfinite(cpu_raw) & (cpu_raw > 100.0)

    mem_pct = np.full(n_raw, np.nan, dtype=np.float64)
    valid_cap = np.isfinite(mem_cap) & (mem_cap > 0.0) & np.isfinite(mem_use)
    mem_pct[valid_cap] = (mem_use[valid_cap] / mem_cap[valid_cap]) * 100.0
    mem_gt_100_mask = valid_cap & (mem_pct > 100.0)

    invalid_raw_mask = (
        non_finite_mask
        | bad_ts_mask
        | negative_mask
        | zero_or_neg_mem_cap_mask
        | cpu_gt_100_mask
        | mem_gt_100_mask
    )

    usable = ~bad_ts_mask
    work = pd.DataFrame(
        {
            "ts": ts_num[usable].astype(np.int64),
            "cpu_util_percent": cpu_raw[usable],
            "mem_util_percent": mem_pct[usable],
            "net_in_bps": net_in_kb[usable] * KB_TO_BYTES,
            "net_out_bps": net_out_kb[usable] * KB_TO_BYTES,
            "disk_read_bytes_per_sec": disk_r_kb[usable] * KB_TO_BYTES,
            "disk_write_bytes_per_sec": disk_w_kb[usable] * KB_TO_BYTES,
            "_invalid_row": invalid_raw_mask[usable],
        }
    )

    # Deduplicate timestamps by mean; any invalid row at a timestamp invalidates that timestamp
    n_unique_ts = int(work["ts"].nunique())
    grouped_ts = work.groupby("ts", sort=True)
    df_dedup = grouped_ts[FEATURES_6].mean()
    ts_has_invalid = grouped_ts["_invalid_row"].any()
    df_dedup.loc[ts_has_invalid, FEATURES_6] = np.nan
    df_dedup["_invalid_ts"] = ts_has_invalid
    df_dedup = df_dedup.reset_index()

    # Resample to 15-minute (900s) intervals by mean without ffill/interpolation
    df_dedup["bin_ts"] = (df_dedup["ts"] // INTERVAL_SEC) * INTERVAL_SEC
    grouped_bin = df_dedup.groupby("bin_ts", sort=True)
    df_15m = grouped_bin[FEATURES_6].mean()
    bin_has_invalid = grouped_bin["_invalid_ts"].any()
    df_15m.loc[bin_has_invalid, FEATURES_6] = np.nan
    df_15m = df_15m.reset_index().rename(columns={"bin_ts": "time_stamp"})

    bin_ts = df_15m["time_stamp"].to_numpy(dtype=np.int64)
    vals = df_15m[FEATURES_6].to_numpy(dtype=np.float64)
    bin_valid = np.isfinite(vals).all(axis=1)

    n_obs_bins = len(df_15m)
    missing_intervals = int((bin_ts[-1] - bin_ts[0]) // INTERVAL_SEC + 1 - n_obs_bins) if n_obs_bins > 0 else 0

    X_list: List[np.ndarray] = []
    y_list: List[float] = []
    pers_list: List[float] = []
    ts_list: List[int] = []

    excl_missing = 0
    excl_invalid = 0
    for i in range(SEQ_LENGTH - 1, n_obs_bins - HORIZON_STEPS):
        start_idx = i - SEQ_LENGTH + 1
        target_idx = i + HORIZON_STEPS
        if (bin_ts[target_idx] - bin_ts[start_idx]) != (SEQ_LENGTH * INTERVAL_SEC):
            excl_missing += 1
            continue
        if not bin_valid[start_idx : target_idx + 1].all():
            excl_invalid += 1
            continue
        X_list.append(vals[start_idx : i + 1].astype(np.float32))
        y_list.append(float(vals[target_idx, 0]))
        pers_list.append(float(vals[i, 0]))
        ts_list.append(int(bin_ts[target_idx]))

    stats = {
        "raw_rows": int(n_raw),
        "duplicate_rows_collapsed": int(len(work) - n_unique_ts),
        "raw_invalid_rows": int(invalid_raw_mask.sum()),
        "observed_15m_bins": int(n_obs_bins),
        "valid_15m_bins": int(bin_valid.sum()),
        "missing_15m_intervals": missing_intervals,
        "windows_excluded_missing_interval": excl_missing,
        "windows_excluded_invalid_obs": excl_invalid,
        "valid_sequences": int(len(y_list)),
    }

    if X_list:
        return (
            np.stack(X_list, axis=0).astype(np.float32),
            np.asarray(y_list, dtype=np.float32).reshape(-1, 1),
            np.asarray(pers_list, dtype=np.float32),
            np.asarray(ts_list, dtype=np.int64),
            stats,
        )
    return (
        np.empty((0, SEQ_LENGTH, len(FEATURES_6)), dtype=np.float32),
        np.empty((0, 1), dtype=np.float32),
        np.empty((0,), dtype=np.float32),
        np.empty((0,), dtype=np.int64),
        stats,
    )


def prepare_bitbrains_splits(dataset_dir: Path, seed: int = SEED) -> Dict[str, Any]:
    """Process all 1,250 Bitbrains VMs and split strictly by VM identity (70/15/15)."""
    csv_files = sorted(dataset_dir.glob("*.csv"), key=lambda p: int(p.stem))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found under {dataset_dir}")

    per_vm_data: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    empty_vm_ids: List[str] = []
    agg_stats = {
        "total_vm_files_processed": len(csv_files),
        "raw_rows_total": 0,
        "duplicate_rows_collapsed": 0,
        "raw_invalid_rows": 0,
        "observed_15m_bins": 0,
        "valid_15m_bins": 0,
        "missing_15m_intervals": 0,
        "windows_excluded_missing_interval": 0,
        "windows_excluded_invalid_obs": 0,
        "valid_sequences_total": 0,
    }

    for idx, csv_path in enumerate(csv_files, start=1):
        vm_id = csv_path.stem
        X_vm, y_vm, p_vm, ts_vm, st = process_single_vm_csv(csv_path)
        for k in (
            "raw_rows_total",
            "duplicate_rows_collapsed",
            "raw_invalid_rows",
            "observed_15m_bins",
            "valid_15m_bins",
            "missing_15m_intervals",
            "windows_excluded_missing_interval",
            "windows_excluded_invalid_obs",
        ):
            src_key = "raw_rows" if k == "raw_rows_total" else k
            agg_stats[k] += st[src_key]
        agg_stats["valid_sequences_total"] += st["valid_sequences"]

        if st["valid_sequences"] > 0:
            per_vm_data[vm_id] = (X_vm, y_vm, p_vm, ts_vm)
        else:
            empty_vm_ids.append(vm_id)

        if idx % 250 == 0 or idx == len(csv_files):
            print(f"  Processed {idx}/{len(csv_files)} VM CSVs...", flush=True)

    valid_vm_ids = sorted(per_vm_data.keys(), key=lambda s: int(s))
    n_valid_vms = len(valid_vm_ids)
    rng = np.random.default_rng(seed)
    perm_idx = rng.permutation(n_valid_vms)
    shuffled_vms = [valid_vm_ids[i] for i in perm_idx]

    n_train_vms = int(round(TRAIN_VM_FRAC * n_valid_vms))
    n_val_vms = int(round(VAL_VM_FRAC * n_valid_vms))
    train_vms = sorted(shuffled_vms[:n_train_vms], key=lambda s: int(s))
    val_vms = sorted(shuffled_vms[n_train_vms : n_train_vms + n_val_vms], key=lambda s: int(s))
    test_vms = sorted(shuffled_vms[n_train_vms + n_val_vms :], key=lambda s: int(s))

    # Strict VM-level split isolation verification
    set_tr, set_va, set_te = set(train_vms), set(val_vms), set(test_vms)
    assert len(set_tr & set_va) == 0, "VM overlap between train and validation!"
    assert len(set_tr & set_te) == 0, "VM overlap between train and test!"
    assert len(set_va & set_te) == 0, "VM overlap between validation and test!"
    assert len(set_tr) + len(set_va) + len(set_te) == n_valid_vms

    def _gather(vm_list: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        Xs, ys, ps, tss, vms = [], [], [], [], []
        for vid in vm_list:
            Xv, yv, pv, tsv = per_vm_data[vid]
            Xs.append(Xv)
            ys.append(yv)
            ps.append(pv)
            tss.append(tsv)
            vms.append(np.full(len(yv), vid, dtype=object))
        return (
            np.concatenate(Xs, axis=0),
            np.concatenate(ys, axis=0),
            np.concatenate(ps, axis=0),
            np.concatenate(tss, axis=0),
            np.concatenate(vms, axis=0),
        )

    X_train_raw, y_train_raw, _, _, train_seq_vms = _gather(train_vms)
    X_val_raw, y_val_raw, pers_val, _, val_seq_vms = _gather(val_vms)
    X_test_raw, y_test_raw, pers_test, test_ts, test_seq_vms = _gather(test_vms)

    # Fit StandardScalers strictly on training VMs only
    scaler_x = StandardScaler()
    scaler_x.fit(X_train_raw.reshape(-1, len(FEATURES_6)))

    scaler_y = StandardScaler()
    scaler_y.fit(y_train_raw)

    def _scale_x(arr: np.ndarray) -> np.ndarray:
        n, seq_len, n_feat = arr.shape
        return scaler_x.transform(arr.reshape(-1, n_feat)).reshape(n, seq_len, n_feat).astype(np.float32)

    X_train_scaled = _scale_x(X_train_raw)
    X_val_scaled = _scale_x(X_val_raw)
    X_test_scaled = _scale_x(X_test_raw)

    y_train_scaled = scaler_y.transform(y_train_raw).astype(np.float32)
    y_val_scaled = scaler_y.transform(y_val_raw).astype(np.float32)
    y_test_scaled = scaler_y.transform(y_test_raw).astype(np.float32)

    split_summary = {
        "total_vm_files_processed": len(csv_files),
        "vms_zero_valid_sequences": len(empty_vm_ids),
        "empty_vm_ids": empty_vm_ids,
        "vms_with_valid_sequences": n_valid_vms,
        "split_vm_counts": {
            "train": len(train_vms),
            "validation": len(val_vms),
            "test": len(test_vms),
        },
        "split_sequence_counts": {
            "train": int(len(y_train_raw)),
            "validation": int(len(y_val_raw)),
            "test": int(len(y_test_raw)),
        },
        "vm_split_isolation_verified": True,
        "train_vm_ids": train_vms,
        "val_vm_ids": val_vms,
        "test_vm_ids": test_vms,
        "preprocessing_aggregation_stats": agg_stats,
    }

    return {
        "X_train": X_train_scaled,
        "X_val": X_val_scaled,
        "X_test": X_test_scaled,
        "y_train_scaled": y_train_scaled,
        "y_val_scaled": y_val_scaled,
        "y_test_scaled": y_test_scaled,
        "y_train_raw": y_train_raw.ravel(),
        "y_val_raw": y_val_raw.ravel(),
        "y_test_raw": y_test_raw.ravel(),
        "persistence_val": pers_val,
        "persistence_test": pers_test,
        "test_vm_ids": test_seq_vms,
        "test_target_ts": test_ts,
        "scaler_x": scaler_x,
        "scaler_y": scaler_y,
        "split_summary": split_summary,
    }


def _predict_batches(model: BitbrainsCPULSTM, X: np.ndarray, batch_size: int = 2048) -> np.ndarray:
    model.eval()
    preds: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i : i + batch_size])
            preds.append(model(xb).cpu().numpy().ravel())
    return np.concatenate(preds, axis=0)


def _measure_cpu_latency(model: BitbrainsCPULSTM, X_test: np.ndarray) -> Dict[str, float]:
    model.eval()
    x1 = torch.from_numpy(X_test[:1])
    xb = torch.from_numpy(X_test[:256])

    with torch.no_grad():
        for _ in range(30):
            _ = model(x1)
            _ = model(xb)

        single_ms: List[float] = []
        for _ in range(300):
            t0 = time.perf_counter()
            _ = model(x1)
            single_ms.append((time.perf_counter() - t0) * 1000.0)

        batch_ms: List[float] = []
        for _ in range(60):
            t0 = time.perf_counter()
            _ = model(xb)
            batch_ms.append((time.perf_counter() - t0) * 1000.0)

    s_arr = np.asarray(single_ms, dtype=np.float64)
    b_arr = np.asarray(batch_ms, dtype=np.float64)
    return {
        "single_sample_mean_ms": round(float(s_arr.mean()), 4),
        "single_sample_p95_ms": round(float(np.percentile(s_arr, 95)), 4),
        "batch256_mean_ms": round(float(b_arr.mean()), 4),
        "batch256_p95_ms": round(float(np.percentile(b_arr, 95)), 4),
    }


def _plot_loss_curve(history: List[Dict[str, float]], best_epoch: int, title: str, out_path: Path) -> None:
    df = pd.DataFrame(history)
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150)
    ax.plot(df["epoch"], df["train_mse_scaled"], label="Training Loss (Scaled MSE)", linewidth=2.0, color="#1f77b4")
    ax.plot(df["epoch"], df["val_mse_scaled"], label="Validation Loss (Scaled MSE)", linewidth=2.0, color="#d62728")
    ax.axvline(best_epoch, color="#555555", linestyle="--", linewidth=1.3, label=f"Best Epoch ({best_epoch})")
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Scaled MSE Loss")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_predictions(
    data: Dict[str, Any],
    y_pred: np.ndarray,
    metrics: Dict[str, Any],
    model_label: str,
    out_path: Path,
) -> None:
    df = pd.DataFrame(
        {
            "vm_id": data["test_vm_ids"],
            "time_stamp": data["test_target_ts"],
            "actual": data["y_test_raw"],
            "pred": y_pred,
            "persistence": data["persistence_test"],
        }
    )

    # Pick two active test VMs with meaningful CPU variance and >= 48 points
    vm_std = df.groupby("vm_id").agg(cnt=("actual", "count"), std=("actual", "std")).dropna()
    active_vms = vm_std[vm_std["cnt"] >= 48].sort_values("std", ascending=False)
    chosen_vms = list(active_vms.index[:2]) if len(active_vms) >= 2 else list(df["vm_id"].unique()[:2])

    fig = plt.figure(figsize=(12, 8.2), dpi=150)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1.0])

    for idx, vid in enumerate(chosen_vms[:2]):
        ax = fig.add_subplot(gs[0, idx])
        sub = df[df["vm_id"] == vid].sort_values("time_stamp").iloc[:96]
        hrs = (sub["time_stamp"] - sub["time_stamp"].iloc[0]) / 3600.0
        ax.plot(hrs, sub["actual"], label="Actual CPU (%)", color="black", linewidth=1.8)
        ax.plot(hrs, sub["pred"], label=model_label, color="#d62728", linewidth=1.6)
        ax.plot(hrs, sub["persistence"], label="Persistence", color="#7f7f7f", linestyle="--", alpha=0.7)
        ax.set_title(f"[Bitbrains VM {vid}] Held-Out Test Trajectory")
        ax.set_xlabel("Hours from First Test Window")
        ax.set_ylabel("CPU Utilization (%)")
        ax.legend(loc="best", fontsize=8)
        ax.grid(alpha=0.3)

    ax_sc = fig.add_subplot(gs[1, :])
    sample_idx = np.arange(len(y_pred))
    if len(sample_idx) > 8000:
        rng = np.random.default_rng(42)
        sample_idx = np.sort(rng.choice(sample_idx, size=8000, replace=False))
    ax_sc.scatter(
        data["y_test_raw"][sample_idx],
        y_pred[sample_idx],
        s=8,
        alpha=0.3,
        color="#1f77b4",
        label="Test Samples (Bitbrains VMs)",
    )
    lo = float(min(data["y_test_raw"].min(), y_pred.min()))
    hi = float(max(data["y_test_raw"].max(), y_pred.max()))
    ax_sc.plot([lo, hi], [lo, hi], "r--", linewidth=1.5, label="Ideal (Actual = Predicted)")
    ax_sc.set_title(
        f"[Bitbrains VM Traces] {model_label} Test — MAE={metrics['MAE']}%, RMSE={metrics['RMSE']}%, R²={metrics['R2']}"
    )
    ax_sc.set_xlabel("Actual CPU Utilization (%)")
    ax_sc.set_ylabel("Predicted CPU Utilization (%)")
    ax_sc.legend(loc="upper left")
    ax_sc.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def train_and_evaluate_one(
    model_tag: str,
    model_label: str,
    bidirectional: bool,
    out_dir: Path,
    data: Dict[str, Any],
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(SEED)

    model = BitbrainsCPULSTM(bidirectional=bidirectional).cpu()
    n_params = model.count_parameters()

    X_train_t = torch.from_numpy(data["X_train"])
    y_train_t = torch.from_numpy(data["y_train_scaled"])
    X_val_t = torch.from_numpy(data["X_val"])
    y_val_t = torch.from_numpy(data["y_val_scaled"])
    n_train = len(X_train_t)
    n_val = len(X_val_t)

    g = torch.Generator()
    g.manual_seed(SEED)

    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=LR_PATIENCE)

    best_val_loss = float("inf")
    best_train_loss = float("inf")
    best_epoch = 0
    best_state = None
    no_improve = 0
    history: List[Dict[str, float]] = []

    t0 = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        perm = torch.randperm(n_train, generator=g)
        tr_sum = 0.0
        for start in range(0, n_train, BATCH_SIZE):
            idx = perm[start : start + BATCH_SIZE]
            xb, yb = X_train_t[idx], y_train_t[idx]
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            tr_sum += float(loss.item()) * len(xb)
        tr_loss = tr_sum / max(n_train, 1)

        model.eval()
        va_sum = 0.0
        val_bs = BATCH_SIZE * 2
        with torch.no_grad():
            for start in range(0, n_val, val_bs):
                xb = X_val_t[start : start + val_bs]
                yb = y_val_t[start : start + val_bs]
                loss = criterion(model(xb), yb)
                va_sum += float(loss.item()) * len(xb)
        va_loss = va_sum / max(n_val, 1)
        scheduler.step(va_loss)

        cur_lr = float(optimizer.param_groups[0]["lr"])
        history.append(
            {
                "epoch": epoch,
                "train_mse_scaled": round(tr_loss, 6),
                "val_mse_scaled": round(va_loss, 6),
                "lr": cur_lr,
            }
        )

        improved = va_loss < best_val_loss - 1e-6
        if improved:
            best_val_loss = va_loss
            best_train_loss = tr_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        print(
            f"  [{model_label}] epoch {epoch:02d}/{MAX_EPOCHS} | train_mse={tr_loss:.6f} | "
            f"val_mse={va_loss:.6f} | lr={cur_lr:.6g} | no_improve={no_improve}/{PATIENCE}",
            flush=True,
        )
        if no_improve >= PATIENCE:
            break

    train_time_sec = round(time.perf_counter() - t0, 2)
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    ckpt_path = out_dir / "model_checkpoint.pt"
    torch.save(
        {
            "model_tag": model_tag,
            "model_label": model_label,
            "is_synthetic_training": False,
            "data_origin": "BITBRAINS_GWA_T12_FASTSTORAGE_2013_8",
            "domain_note": "Trained on real Bitbrains VM traces (not Kubernetes pod telemetry).",
            "features": FEATURES_6,
            "target": TARGET_FEATURE,
            "input_size": len(FEATURES_6),
            "hidden_size": HIDDEN_SIZE,
            "num_layers": NUM_LAYERS,
            "dropout": DROPOUT,
            "head_hidden": HEAD_HIDDEN,
            "bidirectional": bidirectional,
            "seq_length": SEQ_LENGTH,
            "horizon_steps": HORIZON_STEPS,
            "interval_sec": INTERVAL_SEC,
            "best_epoch": best_epoch,
            "best_val_mse_scaled": best_val_loss,
            "state_dict": model.state_dict(),
        },
        ckpt_path,
    )
    joblib.dump(data["scaler_x"], out_dir / "scaler_x.joblib")
    joblib.dump(data["scaler_y"], out_dir / "scaler_y.joblib")

    y_val_pred = data["scaler_y"].inverse_transform(_predict_batches(model, data["X_val"]).reshape(-1, 1)).ravel()
    y_test_pred = data["scaler_y"].inverse_transform(_predict_batches(model, data["X_test"]).reshape(-1, 1)).ravel()

    val_metrics = _compute_metrics(data["y_val_raw"], y_val_pred)
    test_metrics = _compute_metrics(data["y_test_raw"], y_test_pred)
    pers_metrics = _compute_metrics(data["y_test_raw"], data["persistence_test"])
    latency = _measure_cpu_latency(model, data["X_test"])

    # Per-VM metrics on untouched test VMs
    test_df = pd.DataFrame(
        {
            "vm_id": data["test_vm_ids"],
            "time_stamp": data["test_target_ts"],
            "actual_cpu_util_percent": data["y_test_raw"],
            "predicted_cpu_util_percent": y_test_pred,
            "persistence_cpu_util_percent": data["persistence_test"],
        }
    )
    per_vm_rows: List[Dict[str, Any]] = []
    for vid, grp in test_df.groupby("vm_id", sort=False):
        yt = grp["actual_cpu_util_percent"].to_numpy()
        yp = grp["predicted_cpu_util_percent"].to_numpy()
        yper = grp["persistence_cpu_util_percent"].to_numpy()
        mm = _compute_metrics(yt, yp)
        mp = _compute_metrics(yt, yper)
        per_vm_rows.append(
            {
                "vm_id": str(vid),
                "test_sequences": int(len(yt)),
                "actual_cpu_mean": round(float(np.mean(yt)), 4),
                "actual_cpu_std": round(float(np.std(yt)), 4),
                "model_MAE": mm["MAE"],
                "model_RMSE": mm["RMSE"],
                "model_MSE": mm["MSE"],
                "model_R2": mm["R2"],
                "model_MaxAbsError": mm["MaxAbsError"],
                "persistence_MAE": mp["MAE"],
                "persistence_RMSE": mp["RMSE"],
                "persistence_MSE": mp["MSE"],
                "persistence_R2": mp["R2"],
            }
        )
    per_vm_df = pd.DataFrame(per_vm_rows)
    per_vm_df.to_csv(out_dir / "per_vm_metrics.csv", index=False)

    per_vm_summary = {
        "test_vms_evaluated": int(len(per_vm_df)),
        "test_vms_defined_r2": int(per_vm_df["model_R2"].notna().sum()),
        "test_vms_constant_cpu": int(per_vm_df["model_R2"].isna().sum()),
        "median_vm_MAE": round(float(per_vm_df["model_MAE"].median()), 4),
        "median_vm_RMSE": round(float(per_vm_df["model_RMSE"].median()), 4),
        "persistence_median_vm_MAE": round(float(per_vm_df["persistence_MAE"].median()), 4),
        "persistence_median_vm_RMSE": round(float(per_vm_df["persistence_RMSE"].median()), 4),
        "vms_beating_persistence_mae": int((per_vm_df["model_MAE"] < per_vm_df["persistence_MAE"]).sum()),
        "vms_beating_persistence_rmse": int((per_vm_df["model_RMSE"] < per_vm_df["persistence_RMSE"]).sum()),
    }

    split_summary = data["split_summary"]
    cfg_payload = {
        "model_tag": model_tag,
        "model_label": model_label,
        "is_synthetic_training": False,
        "data_origin": "BITBRAINS_GWA_T12_FASTSTORAGE_2013_8",
        "domain_note": "Real Bitbrains VM traces (not Kubernetes pod telemetry).",
        "dataset_path": "fastStorage/2013-8/*.csv",
        "features": FEATURES_6,
        "target_feature": TARGET_FEATURE,
        "seq_length": SEQ_LENGTH,
        "sampling_interval_sec": INTERVAL_SEC,
        "horizon_steps": HORIZON_STEPS,
        "kb_to_bytes_factor": KB_TO_BYTES,
        "vm_splits": {
            "train_vms": split_summary["split_vm_counts"]["train"],
            "val_vms": split_summary["split_vm_counts"]["validation"],
            "test_vms": split_summary["split_vm_counts"]["test"],
            "train_sequences": split_summary["split_sequence_counts"]["train"],
            "val_sequences": split_summary["split_sequence_counts"]["validation"],
            "test_sequences": split_summary["split_sequence_counts"]["test"],
        },
        "architecture": {
            "input_size": len(FEATURES_6),
            "hidden_size": HIDDEN_SIZE,
            "num_layers": NUM_LAYERS,
            "dropout": DROPOUT,
            "head_hidden": HEAD_HIDDEN,
            "bidirectional": bidirectional,
            "num_parameters": n_params,
        },
        "training": {
            "optimizer": "AdamW",
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "scheduler": f"ReduceLROnPlateau(factor=0.5, patience={LR_PATIENCE})",
            "batch_size": BATCH_SIZE,
            "max_epochs": MAX_EPOCHS,
            "early_stopping_patience": PATIENCE,
            "grad_clip_norm": GRAD_CLIP,
            "seed": SEED,
            "epochs_ran": len(history),
            "best_epoch": best_epoch,
            "training_time_sec": train_time_sec,
        },
    }
    (out_dir / "config.json").write_text(json.dumps(cfg_payload, indent=2), encoding="utf-8")
    (out_dir / "split_summary.json").write_text(json.dumps(split_summary, indent=2), encoding="utf-8")

    eval_payload = {
        "model_tag": model_tag,
        "model_label": model_label,
        "is_synthetic_training": False,
        "data_origin": "BITBRAINS_GWA_T12_FASTSTORAGE_2013_8",
        "checkpoint_path": str(ckpt_path),
        "num_parameters": n_params,
        "train_vms": split_summary["split_vm_counts"]["train"],
        "val_vms": split_summary["split_vm_counts"]["validation"],
        "test_vms": split_summary["split_vm_counts"]["test"],
        "train_sequences": int(len(data["y_train_raw"])),
        "val_sequences": int(len(data["y_val_raw"])),
        "test_sequences": int(len(data["y_test_raw"])),
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "training_time_sec": train_time_sec,
        "final_train_mse_scaled": round(best_train_loss, 6),
        "best_val_mse_scaled": round(best_val_loss, 6),
        "validation_metrics_cpu_pct": val_metrics,
        "test_metrics_cpu_pct": test_metrics,
        "persistence_test_cpu_pct": pers_metrics,
        "per_vm_test_summary": per_vm_summary,
        "cpu_inference_latency_ms": latency,
    }
    (out_dir / "evaluation_metrics.json").write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")
    pd.DataFrame(history).to_csv(out_dir / "training_history.csv", index=False)
    pd.DataFrame(
        [
            {"split": "validation", "model": model_label, **val_metrics, "samples": len(data["y_val_raw"])},
            {"split": "test", "model": model_label, **test_metrics, "samples": len(data["y_test_raw"])},
            {"split": "test_persistence", "model": "Persistence", **pers_metrics, "samples": len(data["y_test_raw"])},
        ]
    ).to_csv(out_dir / "evaluation_metrics.csv", index=False)

    test_df["abs_error"] = np.round(np.abs(data["y_test_raw"] - y_test_pred), 4)
    test_df["predicted_cpu_util_percent"] = np.round(test_df["predicted_cpu_util_percent"], 4)
    test_df["actual_cpu_util_percent"] = np.round(test_df["actual_cpu_util_percent"], 4)
    test_df["persistence_cpu_util_percent"] = np.round(test_df["persistence_cpu_util_percent"], 4)
    test_df.to_csv(out_dir / "test_predictions.csv", index=False)

    _plot_loss_curve(history, best_epoch, f"[Bitbrains VM] {model_label} Training vs Validation Loss", out_dir / "loss_curve.png")
    _plot_predictions(data, y_test_pred, test_metrics, model_label, out_dir / "actual_vs_predicted.png")

    print(
        f"[{model_label}] params={n_params:,} | best_epoch={best_epoch}/{len(history)} | "
        f"time={train_time_sec:.2f}s | val_mse={best_val_loss:.6f} | "
        f"TEST MAE={test_metrics['MAE']}, RMSE={test_metrics['RMSE']}, R2={test_metrics['R2']}, "
        f"latency={latency['single_sample_mean_ms']:.4f}/{latency['single_sample_p95_ms']:.4f} ms",
        flush=True,
    )
    return eval_payload


def save_comparison(
    res_lstm: Dict[str, Any],
    res_bilstm: Dict[str, Any],
    split_summary: Dict[str, Any],
    out_dirs: Tuple[Path, Path],
) -> None:
    lm = res_lstm["test_metrics_cpu_pct"]
    bm = res_bilstm["test_metrics_cpu_pct"]
    pm = res_lstm["persistence_test_cpu_pct"]
    ll = res_lstm["cpu_inference_latency_ms"]
    bl = res_bilstm["cpu_inference_latency_ms"]
    vl = res_lstm["per_vm_test_summary"]
    vb = res_bilstm["per_vm_test_summary"]

    rows = [
        {"Metric": "MAE (%)", "Unidirectional_LSTM": lm["MAE"], "Bidirectional_LSTM": bm["MAE"], "Persistence": pm["MAE"], "Delta_BiLSTM_minus_LSTM": round(bm["MAE"] - lm["MAE"], 4)},
        {"Metric": "RMSE (%)", "Unidirectional_LSTM": lm["RMSE"], "Bidirectional_LSTM": bm["RMSE"], "Persistence": pm["RMSE"], "Delta_BiLSTM_minus_LSTM": round(bm["RMSE"] - lm["RMSE"], 4)},
        {"Metric": "MSE (%^2)", "Unidirectional_LSTM": lm["MSE"], "Bidirectional_LSTM": bm["MSE"], "Persistence": pm["MSE"], "Delta_BiLSTM_minus_LSTM": round(bm["MSE"] - lm["MSE"], 4)},
        {"Metric": "R2", "Unidirectional_LSTM": lm["R2"], "Bidirectional_LSTM": bm["R2"], "Persistence": pm["R2"], "Delta_BiLSTM_minus_LSTM": round(bm["R2"] - lm["R2"], 4)},
        {"Metric": "MaxAbsError (%)", "Unidirectional_LSTM": lm["MaxAbsError"], "Bidirectional_LSTM": bm["MaxAbsError"], "Persistence": pm["MaxAbsError"], "Delta_BiLSTM_minus_LSTM": round(bm["MaxAbsError"] - lm["MaxAbsError"], 4)},
        {"Metric": "Median Per-VM MAE (%)", "Unidirectional_LSTM": vl["median_vm_MAE"], "Bidirectional_LSTM": vb["median_vm_MAE"], "Persistence": vl["persistence_median_vm_MAE"], "Delta_BiLSTM_minus_LSTM": round(vb["median_vm_MAE"] - vl["median_vm_MAE"], 4)},
        {"Metric": "Median Per-VM RMSE (%)", "Unidirectional_LSTM": vl["median_vm_RMSE"], "Bidirectional_LSTM": vb["median_vm_RMSE"], "Persistence": vl["persistence_median_vm_RMSE"], "Delta_BiLSTM_minus_LSTM": round(vb["median_vm_RMSE"] - vl["median_vm_RMSE"], 4)},
        {"Metric": "Training Time (sec)", "Unidirectional_LSTM": res_lstm["training_time_sec"], "Bidirectional_LSTM": res_bilstm["training_time_sec"], "Persistence": 0.0, "Delta_BiLSTM_minus_LSTM": round(res_bilstm["training_time_sec"] - res_lstm["training_time_sec"], 2)},
        {"Metric": "CPU Single-Sample Latency Mean (ms)", "Unidirectional_LSTM": ll["single_sample_mean_ms"], "Bidirectional_LSTM": bl["single_sample_mean_ms"], "Persistence": 0.0, "Delta_BiLSTM_minus_LSTM": round(bl["single_sample_mean_ms"] - ll["single_sample_mean_ms"], 4)},
        {"Metric": "CPU Single-Sample Latency P95 (ms)", "Unidirectional_LSTM": ll["single_sample_p95_ms"], "Bidirectional_LSTM": bl["single_sample_p95_ms"], "Persistence": 0.0, "Delta_BiLSTM_minus_LSTM": round(bl["single_sample_p95_ms"] - ll["single_sample_p95_ms"], 4)},
        {"Metric": "Parameters", "Unidirectional_LSTM": res_lstm["num_parameters"], "Bidirectional_LSTM": res_bilstm["num_parameters"], "Persistence": 0, "Delta_BiLSTM_minus_LSTM": res_bilstm["num_parameters"] - res_lstm["num_parameters"]},
    ]
    comp_df = pd.DataFrame(rows)

    better = "Bidirectional LSTM (BiLSTM)" if bm["RMSE"] < lm["RMSE"] else "Unidirectional LSTM"
    sc = split_summary["split_sequence_counts"]
    vc = split_summary["split_vm_counts"]
    ag = split_summary["preprocessing_aggregation_stats"]

    md = "\n".join(
        [
            "# Bitbrains GWA-T-12 VM CPU Forecasting: Unidirectional LSTM vs BiLSTM Comparison",
            "",
            "> **DATASET SCOPE NOTICE:** Both models were trained and evaluated on real **Bitbrains GWA-T-12 (`fastStorage/2013-8/`) VM telemetry traces** split strictly by VM identity (`70% / 15% / 15%`). These results measure VM trace forecasting accuracy and do **not** constitute Kubernetes-specific cluster validation.",
            "",
            "## 1. VM-Level Dataset & Preprocessing Summary",
            f"- **VM Files Processed**: `{split_summary['total_vm_files_processed']:,}` (`{split_summary['vms_with_valid_sequences']:,}` VMs with valid sequences, `{split_summary['vms_zero_valid_sequences']:,}` VMs yielded 0 valid sequences)",
            f"- **VM Split Isolation (`70 / 15 / 15` by VM ID)**: `train={vc['train']}` VMs (`{sc['train']:,}` sequences), `val={vc['validation']}` VMs (`{sc['validation']:,}` sequences), `test={vc['test']}` VMs (`{sc['test']:,}` sequences); zero VM overlap verified.",
            f"- **Raw & Window Filtering**: `{ag['raw_rows_total']:,}` raw rows -> `{ag['duplicate_rows_collapsed']:,}` duplicate timestamps averaged -> `{ag['raw_invalid_rows']:,}` invalid raw rows excluded (no clipping/fabrication) -> `{ag['missing_15m_intervals']:,}` missing 15m intervals (`{ag['windows_excluded_missing_interval']:,}` windows broken) -> `{ag['valid_sequences_total']:,}` valid `(L=10, H=1)` sequences.",
            "",
            "## 2. Controlled Experimental Setup (Identical Except `bidirectional`)",
            f"- **Features (`6`)**: `{', '.join(FEATURES_6)}` (scaled strictly on training VMs via `StandardScaler`)",
            f"- **Shared Architecture & Training**: `hidden_size={HIDDEN_SIZE}`, `num_layers={NUM_LAYERS}`, `dropout={DROPOUT}`, `LayerNorm + Linear({HEAD_HIDDEN}) + ReLU + Linear(1)`, `AdamW(lr={LEARNING_RATE}, wd={WEIGHT_DECAY})`, `ReduceLROnPlateau(factor=0.5, patience={LR_PATIENCE})`, `batch_size={BATCH_SIZE}`, `max_epochs={MAX_EPOCHS}`, `patience={PATIENCE}`, `seed={SEED}`.",
            "",
            f"## 3. Held-Out Test VM Comparison (`{vc['test']}` VMs, `{sc['test']:,}` Sequences)",
            "| Metric | Unidirectional LSTM | Bidirectional LSTM (BiLSTM) | Persistence Baseline | Delta (BiLSTM - LSTM) |",
            "|---|---:|---:|---:|---:|",
            f"| **MAE (%)** | {lm['MAE']:.4f} | {bm['MAE']:.4f} | {pm['MAE']:.4f} | {bm['MAE'] - lm['MAE']:+.4f} |",
            f"| **RMSE (%)** | {lm['RMSE']:.4f} | {bm['RMSE']:.4f} | {pm['RMSE']:.4f} | {bm['RMSE'] - lm['RMSE']:+.4f} |",
            f"| **MSE (%²)** | {lm['MSE']:.4f} | {bm['MSE']:.4f} | {pm['MSE']:.4f} | {bm['MSE'] - lm['MSE']:+.4f} |",
            f"| **R²** | {lm['R2']:.4f} | {bm['R2']:.4f} | {pm['R2']:.4f} | {bm['R2'] - lm['R2']:+.4f} |",
            f"| **Max Abs Error (%)** | {lm['MaxAbsError']:.4f} | {bm['MaxAbsError']:.4f} | {pm['MaxAbsError']:.4f} | {bm['MaxAbsError'] - lm['MaxAbsError']:+.4f} |",
            f"| **Median Per-VM MAE (%)** | {vl['median_vm_MAE']:.4f} | {vb['median_vm_MAE']:.4f} | {vl['persistence_median_vm_MAE']:.4f} | {vb['median_vm_MAE'] - vl['median_vm_MAE']:+.4f} |",
            f"| **Median Per-VM RMSE (%)** | {vl['median_vm_RMSE']:.4f} | {vb['median_vm_RMSE']:.4f} | {vl['persistence_median_vm_RMSE']:.4f} | {vb['median_vm_RMSE'] - vl['median_vm_RMSE']:+.4f} |",
            f"| **VMs Beating Persistence (MAE)** | {vl['vms_beating_persistence_mae']}/{vl['test_vms_evaluated']} | {vb['vms_beating_persistence_mae']}/{vb['test_vms_evaluated']} | — | {vb['vms_beating_persistence_mae'] - vl['vms_beating_persistence_mae']:+d} |",
            f"| **Epochs (Best / Ran)** | {res_lstm['best_epoch']} / {res_lstm['epochs_ran']} | {res_bilstm['best_epoch']} / {res_bilstm['epochs_ran']} | — | — |",
            f"| **Training Time (s)** | {res_lstm['training_time_sec']:.2f} | {res_bilstm['training_time_sec']:.2f} | — | {res_bilstm['training_time_sec'] - res_lstm['training_time_sec']:+.2f} |",
            f"| **CPU Latency Mean / P95 (ms)** | {ll['single_sample_mean_ms']:.4f} / {ll['single_sample_p95_ms']:.4f} | {bl['single_sample_mean_ms']:.4f} / {bl['single_sample_p95_ms']:.4f} | — | {bl['single_sample_mean_ms'] - ll['single_sample_mean_ms']:+.4f} / {bl['single_sample_p95_ms'] - ll['single_sample_p95_ms']:+.4f} |",
            f"| **Parameters** | {res_lstm['num_parameters']:,} | {res_bilstm['num_parameters']:,} | 0 | {res_bilstm['num_parameters'] - res_lstm['num_parameters']:+,} |",
            "",
            f"- **Lower Overall Test RMSE**: **{better}**",
        ]
    ) + "\n"

    for target_dir in out_dirs:
        comp_df.to_csv(target_dir / "comparison.csv", index=False)
        (target_dir / "comparison_report.md").write_text(md, encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    dataset_dir = root / "fastStorage" / "2013-8"
    outputs_root = root / "outputs"
    lstm_dir = outputs_root / "bitbrains_lstm"
    bilstm_dir = outputs_root / "bitbrains_bilstm"

    print(f"Preparing VM-level splits from {dataset_dir}...", flush=True)
    data = prepare_bitbrains_splits(dataset_dir, seed=SEED)
    ss = data["split_summary"]
    print(
        f"Prepared Bitbrains VM splits (L={SEQ_LENGTH}, H={HORIZON_STEPS}, isolation={ss['vm_split_isolation_verified']}): "
        f"train={ss['split_vm_counts']['train']} VMs ({ss['split_sequence_counts']['train']:,} seq), "
        f"val={ss['split_vm_counts']['validation']} VMs ({ss['split_sequence_counts']['validation']:,} seq), "
        f"test={ss['split_vm_counts']['test']} VMs ({ss['split_sequence_counts']['test']:,} seq)",
        flush=True,
    )

    res_lstm = train_and_evaluate_one(
        model_tag="bitbrains_unidirectional_lstm",
        model_label="Unidirectional LSTM (Bitbrains VM)",
        bidirectional=False,
        out_dir=lstm_dir,
        data=data,
    )
    res_bilstm = train_and_evaluate_one(
        model_tag="bitbrains_bilstm",
        model_label="Bidirectional LSTM / BiLSTM (Bitbrains VM)",
        bidirectional=True,
        out_dir=bilstm_dir,
        data=data,
    )
    save_comparison(res_lstm, res_bilstm, ss, (lstm_dir, bilstm_dir))
    print(f"Saved all Bitbrains training artifacts under {lstm_dir} and {bilstm_dir}.", flush=True)


if __name__ == "__main__":
    main()
