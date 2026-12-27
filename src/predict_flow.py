"""
Interactive and CLI DDoS Traffic Classification Tool
Uses the Champion XGBoost Model A (Compact, 14 Features)
Supports:
  - Interactive manual input
  - JSON input via string or file
  - Preset demo verification
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
import xgboost as xgb

MODEL_PATH = "outputs/models/model_A_best.json"
FEATURE_CONFIG = "outputs/features/model_A_compact_features.json"

DEFAULT_BENIGN_EXAMPLE = {
    "Flow Packets/s": 192.38,
    "Flow Bytes/s": 11350.52,
    "Packet Length Mean": 56.20,
    "Packet Length Std": 15.34,
    "Max Packet Length": 73.0,
    "Flow Duration": 20792.0,
    "Flow IAT Mean": 6930.67,
    "Flow IAT Max": 20784.0,
    "Total Backward Packets": 2.0,
    "Bwd Packets/s": 96.19,
    "Total Length of Fwd Packets": 90.0,
    "Down/Up Ratio": 1.0,
    "ACK Flag Count": 0.0,
    "URG Flag Count": 0.0
}

DEFAULT_ATTACK_EXAMPLE = {
    "Flow Packets/s": 10000.0,
    "Flow Bytes/s": 5160000.0,
    "Packet Length Mean": 516.0,
    "Packet Length Std": 0.0,
    "Max Packet Length": 516.0,
    "Flow Duration": 25000.0,
    "Flow IAT Mean": 2.5,
    "Flow IAT Max": 10.0,
    "Total Backward Packets": 0.0,
    "Bwd Packets/s": 0.0,
    "Total Length of Fwd Packets": 100000.0,
    "Down/Up Ratio": 0.0,
    "ACK Flag Count": 0.0,
    "URG Flag Count": 0.0
}

def load_model_and_features():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
    if not os.path.exists(FEATURE_CONFIG):
        raise FileNotFoundError(f"Feature config not found at {FEATURE_CONFIG}")
        
    with open(FEATURE_CONFIG) as f:
        features = json.load(f)["features"]
        
    clf = xgb.XGBClassifier(n_jobs=2)
    clf.load_model(MODEL_PATH)
    return clf, features

def classify_flow(flow_dict, clf, features):
    # Ensure all features exist
    row_data = {}
    for feat in features:
        if feat not in flow_dict:
            raise ValueError(f"Missing required feature: '{feat}'")
        row_data[feat] = float(flow_dict[feat])
        
    df = pd.DataFrame([row_data], columns=features)
    prob_attack = float(clf.predict_proba(df)[:, 1][0])
    is_attack = prob_attack >= 0.50
    confidence = prob_attack if is_attack else (1.0 - prob_attack)
    
    return {
        "prediction": "DDOS ATTACK" if is_attack else "BENIGN",
        "label": 1 if is_attack else 0,
        "attack_probability": prob_attack,
        "benign_probability": 1.0 - prob_attack,
        "confidence_pct": confidence * 100.0,
        "features_evaluated": row_data
    }

def print_result(res):
    print("\n" + "=" * 60)
    print("CLASSIFICATION RESULT")
    print("=" * 60)
    if res["label"] == 1:
        print(f"  >>> RESULT:    \033[91m{res['prediction']}\033[0m (1)")
    else:
        print(f"  >>> RESULT:    \033[92m{res['prediction']}\033[0m (0)")
    print(f"  Confidence:    {res['confidence_pct']:.2f}%")
    print(f"  Attack Prob:   {res['attack_probability']:.6f}")
    print(f"  Benign Prob:   {res['benign_probability']:.6f}")
    print(f"  Threshold:     0.50")
    print("-" * 60)
    print("  Key Conversational Signatures:")
    feats = res["features_evaluated"]
    print(f"    - Flow Packets/s:        {feats['Flow Packets/s']:,.2f}")
    print(f"    - Total Backward Packets: {feats['Total Backward Packets']:.0f}")
    print(f"    - Down/Up Ratio:         {feats['Down/Up Ratio']:.2f}")
    print(f"    - Packet Length Mean:    {feats['Packet Length Mean']:.2f} bytes")
    print(f"    - Packet Length Std:     {feats['Packet Length Std']:.2f}")
    print("=" * 60)

def interactive_mode(clf, features):
    print("\n" + "=" * 60)
    print("INTERACTIVE DDOS TRAFFIC PREDICTION")
    print("Enter the values for the 14 network flow features.")
    print("Press Enter to accept the [default value] shown in brackets.")
    print("=" * 60)
    
    user_input = {}
    for feat in features:
        default_val = DEFAULT_BENIGN_EXAMPLE.get(feat, 0.0)
        prompt = f"  {feat:<28} [{default_val}]: "
        val_str = input(prompt).strip()
        if not val_str:
            user_input[feat] = default_val
        else:
            try:
                user_input[feat] = float(val_str)
            except ValueError:
                print(f"    Invalid number, using default: {default_val}")
                user_input[feat] = default_val
                
    result = classify_flow(user_input, clf, features)
    print_result(result)

def main():
    parser = argparse.ArgumentParser(description="Predict whether a network traffic flow is Benign or DDoS Attack.")
    parser.add_argument("--json", type=str, help="JSON string with the 14 features")
    parser.add_argument("--file", type=str, help="Path to JSON or CSV file containing flow data")
    parser.add_argument("--demo", action="store_true", help="Run self-test on preset Benign and Attack flows")
    parser.add_argument("--interactive", action="store_true", help="Prompt user interactively for each feature")
    args = parser.parse_args()
    
    clf, features = load_model_and_features()
    
    if args.demo:
        print("Running Demo Verification...")
        print("\n[TEST 1: Preset Benign Flow]")
        res_benign = classify_flow(DEFAULT_BENIGN_EXAMPLE, clf, features)
        print_result(res_benign)
        
        print("\n[TEST 2: Preset DDoS Attack Flow]")
        res_attack = classify_flow(DEFAULT_ATTACK_EXAMPLE, clf, features)
        print_result(res_attack)
        return
        
    if args.json:
        data = json.loads(args.json)
        res = classify_flow(data, clf, features)
        print_result(res)
        return
        
    if args.file:
        if args.file.endswith(".json"):
            with open(args.file) as f:
                data = json.load(f)
            if isinstance(data, list):
                for i, row in enumerate(data, 1):
                    print(f"\nFlow #{i}:")
                    res = classify_flow(row, clf, features)
                    print_result(res)
            else:
                res = classify_flow(data, clf, features)
                print_result(res)
        elif args.file.endswith(".csv"):
            df = pd.read_csv(args.file)
            for i, row in df.iterrows():
                print(f"\nFlow #{i+1}:")
                res = classify_flow(row.to_dict(), clf, features)
                print_result(res)
        return
        
    if args.interactive or len(sys.argv) == 1:
        interactive_mode(clf, features)

if __name__ == "__main__":
    main()
