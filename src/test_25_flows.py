"""
Batch Evaluation Script for Trained DDoS Detection Model A (Compact, 14 Features)
Evaluates exactly 25 manually prepared network flow records from a JSON file.

Strictly loads the existing frozen Model A artifact (no retraining) and applies
the exact preprocessing pipeline used during model training.
"""

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "outputs" / "models" / "model_A_best.json"
FEATURE_CONFIG_PATH = PROJECT_ROOT / "outputs" / "features" / "model_A_compact_features.json"

EXPECTED_FLOW_COUNT = 25
DECISION_THRESHOLD = 0.50

# Exact dtypes from dataset/splits/train.parquet produced by src/preprocessing.py
FLOAT32_FEATURES = {
    "Flow Packets/s",
    "Flow Bytes/s",
    "Packet Length Mean",
    "Packet Length Std",
    "Max Packet Length",
    "Flow IAT Mean",
    "Flow IAT Max",
    "Bwd Packets/s",
    "Total Length of Fwd Packets",
    "Down/Up Ratio",
}

INT_FEATURE_DTYPES = {
    "Flow Duration": np.int32,
    "Total Backward Packets": np.int16,
    "ACK Flag Count": np.int8,
    "URG Flag Count": np.int8,
}


def load_model_and_features() -> Tuple[xgb.XGBClassifier, List[str]]:
    """Load the frozen Model A classifier and its 14-feature configuration."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Saved Model A file not found: {MODEL_PATH}")
    if not FEATURE_CONFIG_PATH.exists():
        raise FileNotFoundError(f"Feature config file not found: {FEATURE_CONFIG_PATH}")

    with open(FEATURE_CONFIG_PATH, "r", encoding="utf-8") as f:
        feature_config = json.load(f)

    features = feature_config["features"]
    if len(features) != 14:
        raise ValueError(f"Expected 14 features in config, found {len(features)}.")

    clf = xgb.XGBClassifier(n_jobs=2)
    clf.load_model(str(MODEL_PATH))

    if hasattr(clf, "feature_names_in_") and list(clf.feature_names_in_) != features:
        raise ValueError("Model feature_names_in_ does not match model_A_compact_features.json.")

    return clf, features


def normalize_expected_label(raw_label: Any, index: int) -> Optional[str]:
    """Normalize an optional expected label to 'Benign' or 'Attack', or None if omitted."""
    if raw_label is None:
        return None
    if isinstance(raw_label, float) and math.isnan(raw_label):
        return None

    if isinstance(raw_label, bool):
        raise ValueError(f"Flow #{index}: Invalid boolean expected_label '{raw_label}'. Use 'Benign'/'Attack' or 0/1.")

    if isinstance(raw_label, (int, np.integer)):
        if int(raw_label) == 0:
            return "Benign"
        if int(raw_label) == 1:
            return "Attack"
        raise ValueError(f"Flow #{index}: Numeric expected_label must be 0 (Benign) or 1 (Attack), got {raw_label}.")

    text = str(raw_label).strip().upper()
    if text == "":
        return None
    if text in {"BENIGN", "0"}:
        return "Benign"
    if text in {"ATTACK", "DDOS", "DDOS ATTACK", "1"}:
        return "Attack"

    raise ValueError(
        f"Flow #{index}: Unsupported expected_label '{raw_label}'. "
        "Use 'Benign' or 'Attack' (or 0 / 1)."
    )


def parse_numeric_value(val: Any, feat_name: str, index: int) -> float:
    """Parse a JSON feature value and apply training-consistent inf/-inf -> NaN handling."""
    if val is None:
        return np.nan
    if isinstance(val, bool):
        raise ValueError(f"Flow #{index}: Feature '{feat_name}' cannot be boolean ({val}).")

    if isinstance(val, str):
        cleaned = val.strip().lower()
        if cleaned in {"", "nan", "null", "none"}:
            return np.nan
        if cleaned in {"inf", "+inf", "infinity", "+infinity", "-inf", "-infinity"}:
            return np.nan

    try:
        num = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Flow #{index}: Feature '{feat_name}' has non-numeric value {val!r}.") from exc

    # src/preprocessing.py replaces +inf/-inf with NaN before training
    if math.isinf(num):
        return np.nan
    return num


def load_flow_records(json_path: Path) -> List[Dict[str, Any]]:
    """Load and validate that the JSON file contains exactly 25 flow records."""
    if not json_path.exists():
        raise FileNotFoundError(f"Input JSON file not found: {json_path}")

    with open(json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    if isinstance(payload, dict) and "flows" in payload and isinstance(payload["flows"], list):
        records = payload["flows"]
    elif isinstance(payload, list):
        records = payload
    else:
        raise ValueError(
            "JSON input must be a list of 25 flow objects (or an object with a 'flows' list)."
        )

    if len(records) != EXPECTED_FLOW_COUNT:
        raise ValueError(
            f"Expected exactly {EXPECTED_FLOW_COUNT} network flow records, found {len(records)}."
        )

    for idx, rec in enumerate(records, start=1):
        if not isinstance(rec, dict):
            raise ValueError(f"Flow #{idx} must be a JSON object/dictionary.")

    return records


def preprocess_records(
    records: List[Dict[str, Any]], features: List[str]
) -> Tuple[pd.DataFrame, List[Optional[str]]]:
    """
    Apply the exact training preprocessing pipeline:
      1. Strip whitespace from column names.
      2. Separate optional expected_label from model input features.
      3. Replace inf/-inf with NaN (no scaling or external imputation; XGBoost handles NaN natively).
      4. Downcast numerical columns to training dtypes (float32 / int32 / int16 / int8).
    """
    feature_rows: List[Dict[str, float]] = []
    expected_labels: List[Optional[str]] = []

    for idx, raw_rec in enumerate(records, start=1):
        stripped_rec = {str(k).strip(): v for k, v in raw_rec.items()}

        # Extract optional expected label separately; never include in model features
        expected_labels.append(normalize_expected_label(stripped_rec.get("expected_label"), idx))

        missing = [feat for feat in features if feat not in stripped_rec]
        if missing:
            raise ValueError(
                f"Flow #{idx} is missing required Model A feature(s): {', '.join(missing)}"
            )

        row = {feat: parse_numeric_value(stripped_rec[feat], feat, idx) for feat in features}
        feature_rows.append(row)

    X_df = pd.DataFrame(feature_rows, columns=features)

    # Replace any remaining infinities with NaN
    X_df = X_df.replace([np.inf, -np.inf], np.nan)

    # Apply training numerical downcasting (float32 for float cols; int32/int16/int8 for int cols)
    for col in features:
        if col in FLOAT32_FEATURES:
            X_df[col] = X_df[col].astype(np.float32)
        elif col in INT_FEATURE_DTYPES:
            target_dtype = INT_FEATURE_DTYPES[col]
            if X_df[col].isna().any():
                # Preserve NaN without failing integer cast
                X_df[col] = X_df[col].astype(np.float32)
            else:
                # Check values are integer-valued and within target dtype bounds
                series_vals = X_df[col]
                if (series_vals % 1 == 0).all():
                    info = np.iinfo(target_dtype)
                    if (series_vals >= info.min).all() and (series_vals <= info.max).all():
                        X_df[col] = series_vals.astype(target_dtype)
                    else:
                        X_df[col] = series_vals.astype(np.int64)
                else:
                    X_df[col] = series_vals.astype(np.float32)

    assert list(X_df.columns) == features, "Feature column mismatch after preprocessing."
    assert len(X_df.columns) == 14, "Feature count must be exactly 14."
    return X_df, expected_labels


def evaluate_and_display(
    clf: xgb.XGBClassifier,
    X_df: pd.DataFrame,
    expected_labels: List[Optional[str]],
) -> None:
    """Run Model A inference and display results table, counts, and conditional accuracy."""
    attack_probs = clf.predict_proba(X_df)[:, 1]
    predicted_labels = ["Attack" if float(p) >= DECISION_THRESHOLD else "Benign" for p in attack_probs]

    benign_count = sum(1 for lbl in predicted_labels if lbl == "Benign")
    attack_count = sum(1 for lbl in predicted_labels if lbl == "Attack")

    labeled_indices = [i for i, exp in enumerate(expected_labels) if exp is not None]
    has_expected_labels = len(labeled_indices) > 0

    correct_count = 0
    incorrect_count = 0

    print("=" * 72)
    print("MODEL A (COMPACT 14-FEATURE XGBOOST) - 25 FLOW EVALUATION RESULTS")
    print("=" * 72)
    header = f"{'Input #':<8} | {'Expected Label':<15} | {'Predicted Label':<15} | {'Attack Prob':<11} | {'Status'}"
    print(header)
    print("-" * len(header))

    for i, (exp, pred, prob) in enumerate(zip(expected_labels, predicted_labels, attack_probs), start=1):
        if exp is None:
            exp_disp = "N/A"
            status = "N/A"
        else:
            exp_disp = exp
            if pred == exp:
                status = "Correct"
                correct_count += 1
            else:
                status = "Incorrect"
                incorrect_count += 1

        print(f"{i:<8} | {exp_disp:<15} | {pred:<15} | {float(prob):<11.6f} | {status}")

    print("-" * len(header))
    print("\nSUMMARY")
    print(f"  Total Inputs Evaluated : {len(predicted_labels)}")
    print(f"  Benign Predictions     : {benign_count}")
    print(f"  Attack Predictions     : {attack_count}")

    if has_expected_labels:
        print(f"  Correct Predictions    : {correct_count}")
        print(f"  Incorrect Predictions  : {incorrect_count}")
        accuracy = (correct_count / len(labeled_indices)) * 100.0
        if len(labeled_indices) == len(predicted_labels):
            print(f"  Accuracy               : {correct_count}/{len(labeled_indices)} ({accuracy:.2f}%)")
        else:
            print(
                f"  Accuracy (labeled only): {correct_count}/{len(labeled_indices)} ({accuracy:.2f}%)"
            )
    else:
        print("  Correct Predictions    : N/A (expected labels not supplied)")
        print("  Incorrect Predictions  : N/A (expected labels not supplied)")
        print("  Accuracy               : Not calculated (no expected labels supplied)")
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test trained Model A (14-feature XGBoost) on 25 network flow records from a JSON file."
    )
    parser.add_argument(
        "input_file",
        nargs="?",
        type=str,
        help="Path to the JSON file containing 25 network flow records.",
    )
    parser.add_argument(
        "--file",
        dest="file_opt",
        type=str,
        help="Path to the JSON file containing 25 network flow records.",
    )
    args = parser.parse_args()

    file_arg = args.file_opt or args.input_file
    if not file_arg:
        parser.error("Please provide a JSON file path (e.g., --file flows_25.json).")

    try:
        clf, features = load_model_and_features()
        records = load_flow_records(Path(file_arg))
        X_df, expected_labels = preprocess_records(records, features)
        evaluate_and_display(clf, X_df, expected_labels)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
