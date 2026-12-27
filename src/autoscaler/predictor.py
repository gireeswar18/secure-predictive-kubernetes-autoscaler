"""Read-only LSTM inference wrapper reusing the trained Bitbrains checkpoint and scalers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import torch
import torch.nn as nn

from src.autoscaler.config import PredictorConfig
from src.autoscaler.prom_window_fetcher import TelemetryWindow, validate_telemetry_window


class ModelCompatibilityError(RuntimeError):
    """Raised when checkpoint, config, or scaler metadata mismatch expected schema."""


class CPUForecastLSTM(nn.Module):
    """LSTM architecture matching `outputs/bitbrains_lstm/config.json`."""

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


@dataclass(frozen=True)
class PredictionResult:
    """Structured next-15-minute CPU forecast."""

    model_id: str
    predicted_cpu_util_percent: float
    last_observed_cpu_util_percent: float
    predicted_scaled_value: float
    horizon_minutes: int
    window_start_iso: str
    window_end_iso: str
    target_iso: str
    inference_latency_ms: float
    num_parameters: int


class CPUPredictor:
    """Loads frozen model + scalers once and runs deterministic CPU forecasts."""

    def __init__(self, cfg: PredictorConfig) -> None:
        self.cfg = cfg
        if torch.get_num_threads() > 1:
            torch.set_num_threads(1)
        self.model, self.scaler_x, self.scaler_y, self.model_cfg = self._load_artifacts(cfg.model_dir)
        self.model_id = str(self.model_cfg.get("model_tag", cfg.model_dir.name))
        self.num_parameters = self.model.count_parameters()
        with torch.no_grad():
            dummy = torch.zeros(
                (1, self.cfg.seq_length, len(self.cfg.expected_features)),
                dtype=torch.float32,
            )
            self.model(dummy)

    def _load_artifacts(self, model_dir: Path) -> Tuple[CPUForecastLSTM, Any, Any, Dict[str, Any]]:
        cfg_path = model_dir / "config.json"
        ckpt_path = model_dir / "model_checkpoint.pt"
        sx_path = model_dir / "scaler_x.joblib"
        sy_path = model_dir / "scaler_y.joblib"

        for fp in (cfg_path, ckpt_path, sx_path, sy_path):
            if not fp.exists():
                raise ModelCompatibilityError(f"Missing required model artifact: {fp}")

        model_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        scaler_x = joblib.load(sx_path)
        scaler_y = joblib.load(sy_path)

        expected = list(self.cfg.expected_features)
        if list(model_cfg.get("features", [])) != expected or list(ckpt.get("features", [])) != expected:
            raise ModelCompatibilityError("Model feature order does not match expected FEATURES_6")
        if model_cfg.get("target_feature") != self.cfg.target_feature or ckpt.get("target") != self.cfg.target_feature:
            raise ModelCompatibilityError("Target feature mismatch")
        if int(model_cfg.get("seq_length", -1)) != self.cfg.seq_length or int(ckpt.get("seq_length", -1)) != self.cfg.seq_length:
            raise ModelCompatibilityError("Sequence length mismatch")
        if int(model_cfg.get("sampling_interval_sec", -1)) != self.cfg.interval_sec or int(ckpt.get("interval_sec", -1)) != self.cfg.interval_sec:
            raise ModelCompatibilityError("Sampling interval mismatch")
        if int(getattr(scaler_x, "n_features_in_", -1)) != len(expected):
            raise ModelCompatibilityError("scaler_x feature count mismatch")
        if int(getattr(scaler_y, "n_features_in_", -1)) != 1:
            raise ModelCompatibilityError("scaler_y feature count mismatch")

        arch = model_cfg["architecture"]
        if bool(arch["bidirectional"]) != bool(ckpt["bidirectional"]):
            raise ModelCompatibilityError("Bidirectional flag mismatch between config and checkpoint")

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
        return model, scaler_x, scaler_y, model_cfg

    def predict(self, window: TelemetryWindow) -> PredictionResult:
        """Validate window, scale inputs, run inference, and inverse-transform CPU prediction."""
        validate_telemetry_window(
            X=window.X,
            timestamps=window.timestamps,
            features=window.features,
            expected_features=self.cfg.expected_features,
            seq_length=self.cfg.seq_length,
            interval_sec=self.cfg.interval_sec,
        )

        n_feat = len(self.cfg.expected_features)
        X_scaled = (
            self.scaler_x.transform(window.X.reshape(-1, n_feat))
            .reshape(1, self.cfg.seq_length, n_feat)
            .astype(np.float32)
        )
        x_tensor = torch.from_numpy(X_scaled)

        with torch.no_grad():
            t0 = time.perf_counter()
            pred_scaled = self.model(x_tensor).cpu().numpy().reshape(-1, 1)
            latency_ms = (time.perf_counter() - t0) * 1000.0

        pred_cpu = float(self.scaler_y.inverse_transform(pred_scaled).ravel()[0])
        if not np.isfinite(pred_cpu):
            raise ModelCompatibilityError(f"Model produced non-finite prediction: {pred_cpu}")

        target_ts = int(window.timestamps[-1]) + self.cfg.interval_sec
        target_iso = datetime.fromtimestamp(target_ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        return PredictionResult(
            model_id=self.model_id,
            predicted_cpu_util_percent=round(pred_cpu, 4),
            last_observed_cpu_util_percent=round(window.last_observed_cpu_util_percent, 4),
            predicted_scaled_value=round(float(pred_scaled.ravel()[0]), 6),
            horizon_minutes=self.cfg.horizon_minutes,
            window_start_iso=window.window_start_iso,
            window_end_iso=window.window_end_iso,
            target_iso=target_iso,
            inference_latency_ms=round(latency_ms, 4),
            num_parameters=self.num_parameters,
        )
