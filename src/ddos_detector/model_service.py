"""Model A inference integration reusing src/predict_flow.py without modifying artifacts."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional

from src import predict_flow
from src.ddos_detector.feature_extractor import MODEL_A_FEATURES


ROOT_DIR = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class FlowPredictionResult:
    """Structured prediction returned by frozen Model A (threshold = 0.50)."""

    prediction: str
    label: int
    attack_probability: float
    benign_probability: float
    confidence_pct: float
    inference_latency_ms: float
    threshold: float = 0.50


class ModelAInferenceService:
    """Thread-safe wrapper around src.predict_flow for live flow classification.

    Reuses `src/predict_flow.py` (`load_model_and_features`, `classify_flow`),
    `outputs/models/model_A_best.json`, and `outputs/features/model_A_compact_features.json`
    without retraining or altering thresholds.
    """

    def __init__(
        self,
        model_path: Optional[Path] = None,
        feature_config_path: Optional[Path] = None,
    ) -> None:
        self._lock = threading.Lock()
        self.model_path = Path(model_path or (ROOT_DIR / predict_flow.MODEL_PATH))
        self.feature_config_path = Path(feature_config_path or (ROOT_DIR / predict_flow.FEATURE_CONFIG))

        # Preserve src/predict_flow.py loader behavior while supporting arbitrary working dirs
        orig_cwd = os.getcwd()
        orig_model = predict_flow.MODEL_PATH
        orig_feat = predict_flow.FEATURE_CONFIG
        try:
            predict_flow.MODEL_PATH = str(self.model_path)
            predict_flow.FEATURE_CONFIG = str(self.feature_config_path)
            self.clf, self.features = predict_flow.load_model_and_features()
        finally:
            predict_flow.MODEL_PATH = orig_model
            predict_flow.FEATURE_CONFIG = orig_feat
            os.chdir(orig_cwd)

        if tuple(self.features) != MODEL_A_FEATURES:
            raise ValueError(f"Loaded Model A features mismatch expected order: {self.features}")

        self.inferences_total = 0
        self.benign_total = 0
        self.attack_total = 0
        self.errors_total = 0

    def validate_record(self, flow_record: Dict[str, Any]) -> Dict[str, float]:
        """Validate all 14 feature keys, exact order, types, and non-negative values."""
        if not isinstance(flow_record, dict):
            raise ValueError("flow_record must be a dict")
        missing = [f for f in self.features if f not in flow_record]
        if missing:
            raise ValueError(f"Missing required Model A feature(s): {', '.join(missing)}")

        validated: Dict[str, float] = {}
        for feat in self.features:
            raw_val = flow_record[feat]
            if raw_val is None or isinstance(raw_val, bool):
                raise ValueError(f"Invalid value for feature '{feat}': {raw_val!r}")
            num = float(raw_val)
            if math.isinf(num):
                raise ValueError(f"Infinite value not permitted for '{feat}'; convert to NaN first")
            if not math.isnan(num) and num < 0.0:
                raise ValueError(f"Negative value for '{feat}': {num}")
            validated[feat] = num
        return validated

    def predict(self, flow_record: Dict[str, Any]) -> FlowPredictionResult:
        """Validate feature vector and invoke src.predict_flow.classify_flow."""
        try:
            clean_record = self.validate_record(flow_record)
            t0 = time.perf_counter()
            with self._lock:
                res = predict_flow.classify_flow(clean_record, self.clf, self.features)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                self.inferences_total += 1
                if int(res["label"]) == 1:
                    self.attack_total += 1
                else:
                    self.benign_total += 1
            return FlowPredictionResult(
                prediction=str(res["prediction"]),
                label=int(res["label"]),
                attack_probability=float(res["attack_probability"]),
                benign_probability=float(res["benign_probability"]),
                confidence_pct=float(res["confidence_pct"]),
                inference_latency_ms=round(latency_ms, 4),
            )
        except Exception:
            with self._lock:
                self.errors_total += 1
            raise

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "model_path": str(self.model_path),
                "feature_count": len(self.features),
                "threshold": 0.50,
                "inferences_total": self.inferences_total,
                "benign_total": self.benign_total,
                "attack_total": self.attack_total,
                "errors_total": self.errors_total,
            }
