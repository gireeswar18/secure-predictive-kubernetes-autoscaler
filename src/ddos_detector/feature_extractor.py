"""CIC-DDoS2019-compatible 14-feature extractor matching Model A's exact contract."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.ddos_detector.flow_monitor import CompletedFlow


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_FEATURE_CONFIG_PATH = ROOT_DIR / "outputs" / "features" / "model_A_compact_features.json"

MODEL_A_FEATURES: Tuple[str, ...] = (
    "Flow Packets/s",
    "Flow Bytes/s",
    "Packet Length Mean",
    "Packet Length Std",
    "Max Packet Length",
    "Flow Duration",
    "Flow IAT Mean",
    "Flow IAT Max",
    "Total Backward Packets",
    "Bwd Packets/s",
    "Total Length of Fwd Packets",
    "Down/Up Ratio",
    "ACK Flag Count",
    "URG Flag Count",
)


class FeatureExtractionError(ValueError):
    """Raised when a CompletedFlow cannot yield a valid 14-feature vector."""


def load_expected_features(config_path: Path = DEFAULT_FEATURE_CONFIG_PATH) -> List[str]:
    """Load and verify the 14-feature list from outputs/features/model_A_compact_features.json."""
    if not config_path.exists():
        raise FileNotFoundError(f"Feature config not found: {config_path}")
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    feats = list(payload.get("features") or [])
    if tuple(feats) != MODEL_A_FEATURES:
        raise FeatureExtractionError(
            f"Feature config mismatch: {feats} != {list(MODEL_A_FEATURES)}"
        )
    return feats


class CICFlowFeatureExtractor:
    """Extracts the exact 14 CIC-DDoS2019 features expected by Model A.

    Verified against `dataset/splits/test.parquet`, `src/preprocessing.py`, and
    `src/test_25_flows.py`:
    - `Flow Duration`, `Flow IAT Mean`, `Flow IAT Max` are in microseconds.
    - `Flow Packets/s`, `Flow Bytes/s`, `Bwd Packets/s` use duration in seconds (`duration_us / 1e6`).
    - Zero-duration flows (`Flow Duration == 0`) yield `NaN` for `Flow Packets/s` and
      `Flow Bytes/s` (matching `preprocessing.py` inf -> NaN) and `0.0` for `Bwd Packets/s`
      when `Total Backward Packets == 0` (or `NaN` when `Total Backward Packets > 0`).
    - `Packet Length Mean`, `Packet Length Std` (`ddof=1`), and `Max Packet Length`
      operate on L4 payload lengths following CICFlowMeter's `flowLengthStats`.
    - `Down/Up Ratio` is integer floor division `bwd_packets // fwd_packets` (0.0 if fwd == 0).
    - `ACK Flag Count` and `URG Flag Count` are binary indicators (`0` or `1`).
    """

    def __init__(self, feature_config_path: Optional[Path] = None) -> None:
        if feature_config_path is not None:
            self.features = load_expected_features(feature_config_path)
        elif DEFAULT_FEATURE_CONFIG_PATH.exists():
            self.features = load_expected_features(DEFAULT_FEATURE_CONFIG_PATH)
        else:
            self.features = list(MODEL_A_FEATURES)

    def extract(self, flow: CompletedFlow) -> Dict[str, float]:
        """Compute and validate all 14 features in exact Model A order."""
        if flow.total_packets <= 0 or flow.fwd_packets <= 0:
            raise FeatureExtractionError(
                f"Incomplete flow {flow.flow_id}: fwd={flow.fwd_packets}, bwd={flow.bwd_packets}"
            )
        if flow.last_ts_us < flow.first_ts_us:
            raise FeatureExtractionError(
                f"Invalid timestamps on flow {flow.flow_id}: last={flow.last_ts_us} < first={flow.first_ts_us}"
            )

        duration_us = int(flow.duration_us)
        total_pkts = int(flow.total_packets)
        total_bytes = float(flow.fwd_payload_bytes + flow.bwd_payload_bytes)

        if duration_us > 0:
            duration_sec = float(duration_us) / 1_000_000.0
            flow_packets_s = float(np.float32(total_pkts / duration_sec))
            flow_bytes_s = float(np.float32(total_bytes / duration_sec))
            bwd_packets_s = float(np.float32(flow.bwd_packets / duration_sec))
        else:
            # Matches CICFlowMeter + src/preprocessing.py (inf -> NaN, 0/0 -> 0.0 for Bwd Packets/s)
            flow_packets_s = float("nan")
            flow_bytes_s = float("nan")
            bwd_packets_s = float("nan") if flow.bwd_packets > 0 else 0.0

        pkt_len_mean = float(np.float32(flow.pkt_stat_mean))
        pkt_len_std = float(np.float32(flow.pkt_length_std))
        max_pkt_len = float(np.float32(flow.max_payload_len))

        if flow.iat_count > 0:
            iat_mean = float(np.float32(flow.iat_sum_us / float(flow.iat_count)))
            iat_max = float(np.float32(flow.iat_max_us))
        else:
            iat_mean = 0.0
            iat_max = 0.0

        down_up_ratio = float(np.float32(flow.bwd_packets // flow.fwd_packets))

        # Clamp integer fields to training dtypes from src/test_25_flows.py
        flow_duration_val = int(np.clip(duration_us, 0, np.iinfo(np.int32).max))
        total_bwd_val = int(np.clip(flow.bwd_packets, 0, np.iinfo(np.int16).max))
        fwd_bytes_val = float(np.float32(flow.fwd_payload_bytes))
        ack_val = 1 if flow.ack_seen else 0
        urg_val = 1 if flow.urg_seen else 0

        raw_record: Dict[str, Any] = {
            "Flow Packets/s": flow_packets_s,
            "Flow Bytes/s": flow_bytes_s,
            "Packet Length Mean": pkt_len_mean,
            "Packet Length Std": pkt_len_std,
            "Max Packet Length": max_pkt_len,
            "Flow Duration": flow_duration_val,
            "Flow IAT Mean": iat_mean,
            "Flow IAT Max": iat_max,
            "Total Backward Packets": total_bwd_val,
            "Bwd Packets/s": bwd_packets_s,
            "Total Length of Fwd Packets": fwd_bytes_val,
            "Down/Up Ratio": down_up_ratio,
            "ACK Flag Count": ack_val,
            "URG Flag Count": urg_val,
        }

        ordered: Dict[str, float] = {}
        for feat in self.features:
            val = raw_record[feat]
            if isinstance(val, float) and math.isinf(val):
                val = float("nan")
            ordered[feat] = val

        # Validate non-rate features are strictly finite and non-negative
        for feat, val in ordered.items():
            if feat in ("Flow Packets/s", "Flow Bytes/s", "Bwd Packets/s"):
                if math.isnan(float(val)):
                    continue
            if not math.isfinite(float(val)) or float(val) < 0.0:
                raise FeatureExtractionError(f"Invalid value for feature '{feat}': {val!r}")

        return ordered
