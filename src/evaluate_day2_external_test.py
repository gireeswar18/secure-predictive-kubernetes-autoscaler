"""
Official CIC-DDoS2019 Day 2 External Test Dataset Evaluation Script
Task 9: Frozen Evaluation of Model A (Compact, 14 features) and Model B (Extended, 49 features)
Strict Rules:
- No model modification, no retraining, no threshold tuning (fixed threshold = 0.5)
- Zero exposure of Day 2 data to training/validation
- Exact global ROC-AUC and PR-AUC calculated across all 20,364,525 rows
- Memory-efficient batch streaming to avoid RAM exhaustion
"""

import os
import sys
import time
import json
import psutil
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix
)

TOTAL_EXPECTED_ROWS = 20_364_525
FILES = [
    "LDAP.parquet",
    "MSSQL.parquet",
    "NetBIOS.parquet",
    "Portmap.parquet",
    "Syn.parquet",
    "UDP.parquet",
    "UDPLag.parquet"
]

LABEL_MAP = {
    "BENIGN": 0,
    "LDAP": 1,
    "MSSQL": 2,
    "NetBIOS": 3,
    "Portmap": 4,
    "Syn": 5,
    "UDP": 6,
    "UDPLag": 7
}
INV_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}

def load_feature_configs():
    with open("outputs/features/model_A_compact_features.json") as f:
        conf_a = json.load(f)
    with open("outputs/features/model_B_extended_features.json") as f:
        conf_b = json.load(f)
    return conf_a["features"], conf_b["features"]

def compute_metrics_from_counts(tp, tn, fp, fn, y_true_slice=None, y_prob_slice=None):
    total = tp + tn + fp + fn
    acc = (tp + tn) / total if total > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    
    roc_auc = float("nan")
    pr_auc = float("nan")
    if y_true_slice is not None and y_prob_slice is not None:
        # Check if both classes are present
        if len(np.unique(y_true_slice)) > 1:
            try:
                roc_auc = float(roc_auc_score(y_true_slice, y_prob_slice))
                pr_auc = float(average_precision_score(y_true_slice, y_prob_slice))
            except Exception as e:
                print(f"Warning computing AUC: {e}")
                
    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1_score": float(f1),
        "specificity": float(spec),
        "false_positive_rate": float(fpr),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "total": int(total)
    }

def main():
    total_start = time.time()
    print("=" * 80)
    print("TASK 9: DAY 2 EXTERNAL TEST DATASET EVALUATION (20,364,525 ROWS)")
    print("=" * 80)
    
    # 1. Output directory
    out_dir = "outputs/external_test"
    os.makedirs(out_dir, exist_ok=True)
    
    # 2. Load feature configurations
    feats_a, feats_b = load_feature_configs()
    print(f"Loaded feature configurations:")
    print(f"  - Model A (Compact):  {len(feats_a)} features")
    print(f"  - Model B (Extended): {len(feats_b)} features")
    
    # Required columns from Parquet files
    needed_cols = sorted(list(set(feats_a + feats_b))) + ["target_binary", "source_attack_label"]
    print(f"  - Total unique columns to read: {len(needed_cols)}")
    
    # 3. Load Frozen XGBoost Models
    print("\nLoading frozen XGBoost models from outputs/models/...")
    model_a_path = "outputs/models/model_A_best.json"
    model_b_path = "outputs/models/model_B_best.json"
    
    clf_a = xgb.XGBClassifier(n_jobs=4)
    clf_a.load_model(model_a_path)
    print(f"  - Loaded Model A: {model_a_path} (n_features={clf_a.n_features_in_})")
    
    clf_b = xgb.XGBClassifier(n_jobs=4)
    clf_b.load_model(model_b_path)
    print(f"  - Loaded Model B: {model_b_path} (n_features={clf_b.n_features_in_})")
    
    # 4. Allocate global arrays for all 20,364,525 rows
    print(f"\nPre-allocating arrays for {TOTAL_EXPECTED_ROWS:,} samples...")
    y_true_global = np.empty(TOTAL_EXPECTED_ROWS, dtype=np.uint8)
    y_prob_a_global = np.empty(TOTAL_EXPECTED_ROWS, dtype=np.float32)
    y_prob_b_global = np.empty(TOTAL_EXPECTED_ROWS, dtype=np.float32)
    attack_labels_arr = np.empty(TOTAL_EXPECTED_ROWS, dtype=np.uint8)
    
    file_slices = {}
    current_idx = 0
    t_inference_a_total = 0.0
    t_inference_b_total = 0.0
    
    print("\nStreaming through Day 2 external test files...")
    batch_size = 250_000
    
    for f_idx, fname in enumerate(FILES, 1):
        fpath = os.path.join("dataset/external_test", fname)
        file_start_idx = current_idx
        t_file_start = time.time()
        
        pq_file = pq.ParquetFile(fpath)
        file_num_rows = pq_file.metadata.num_rows
        print(f"[{f_idx}/{len(FILES)}] Reading {fname} ({file_num_rows:,} rows)...")
        
        rows_processed_file = 0
        for batch in pq_file.iter_batches(batch_size=batch_size, columns=needed_cols):
            b_df = batch.to_pandas()
            b_len = len(b_df)
            end_idx = current_idx + b_len
            
            # Ground truth
            y_b = b_df["target_binary"].values.astype(np.uint8)
            y_true_global[current_idx:end_idx] = y_b
            
            # Track attack labels via uint8 codes
            attack_labels_arr[current_idx:end_idx] = b_df["source_attack_label"].map(LABEL_MAP).values.astype(np.uint8)
            
            # Inference Model A
            t0 = time.time()
            prob_a = clf_a.predict_proba(b_df[feats_a])[:, 1]
            t_inference_a_total += (time.time() - t0)
            y_prob_a_global[current_idx:end_idx] = prob_a
            
            # Inference Model B
            t0 = time.time()
            prob_b = clf_b.predict_proba(b_df[feats_b])[:, 1]
            t_inference_b_total += (time.time() - t0)
            y_prob_b_global[current_idx:end_idx] = prob_b
            
            current_idx = end_idx
            rows_processed_file += b_len
            
        file_end_idx = current_idx
        file_elapsed = time.time() - t_file_start
        file_slices[fname] = (file_start_idx, file_end_idx)
        print(f"    Completed {fname}: {rows_processed_file:,} rows in {file_elapsed:.2f}s "
              f"(RAM: {psutil.virtual_memory().used / (1024**3):.2f} GB)")
              
    print(f"\nAll files processed! Total rows evaluated: {current_idx:,} (Expected: {TOTAL_EXPECTED_ROWS:,})")
    assert current_idx == TOTAL_EXPECTED_ROWS, f"Row count mismatch! {current_idx} vs {TOTAL_EXPECTED_ROWS}"
    
    # 5. Predictions at fixed threshold = 0.5
    print("\nApplying fixed decision threshold = 0.5...")
    y_pred_a_global = (y_prob_a_global >= 0.5).astype(np.uint8)
    y_pred_b_global = (y_prob_b_global >= 0.5).astype(np.uint8)
    
    # 6. PART 1: OVERALL EXTERNAL EVALUATION METRICS
    print("\n" + "=" * 80)
    print("CALCULATING GLOBAL OVERALL METRICS ON ALL 20,364,525 ROWS...")
    print("=" * 80)
    
    # Confusion matrices
    cm_a = confusion_matrix(y_true_global, y_pred_a_global)
    tn_a, fp_a, fn_a, tp_a = cm_a.ravel()
    
    cm_b = confusion_matrix(y_true_global, y_pred_b_global)
    tn_b, fp_b, fn_b, tp_b = cm_b.ravel()
    
    print("Computing global ROC-AUC and PR-AUC for Model A...")
    t_auc_start = time.time()
    roc_auc_a = float(roc_auc_score(y_true_global, y_prob_a_global))
    pr_auc_a = float(average_precision_score(y_true_global, y_prob_a_global))
    print(f"  - Model A ROC-AUC: {roc_auc_a:.6f}, PR-AUC: {pr_auc_a:.6f} ({time.time() - t_auc_start:.2f}s)")
    
    print("Computing global ROC-AUC and PR-AUC for Model B...")
    t_auc_start = time.time()
    roc_auc_b = float(roc_auc_score(y_true_global, y_prob_b_global))
    pr_auc_b = float(average_precision_score(y_true_global, y_prob_b_global))
    print(f"  - Model B ROC-AUC: {roc_auc_b:.6f}, PR-AUC: {pr_auc_b:.6f} ({time.time() - t_auc_start:.2f}s)")
    
    metrics_a_overall = compute_metrics_from_counts(tp_a, tn_a, fp_a, fn_a)
    metrics_a_overall["roc_auc"] = roc_auc_a
    metrics_a_overall["pr_auc"] = pr_auc_a
    metrics_a_overall["inference_time_seconds"] = t_inference_a_total
    metrics_a_overall["throughput_flows_per_sec"] = TOTAL_EXPECTED_ROWS / t_inference_a_total
    metrics_a_overall["latency_us_per_flow"] = (t_inference_a_total / TOTAL_EXPECTED_ROWS) * 1_000_000
    
    metrics_b_overall = compute_metrics_from_counts(tp_b, tn_b, fp_b, fn_b)
    metrics_b_overall["roc_auc"] = roc_auc_b
    metrics_b_overall["pr_auc"] = pr_auc_b
    metrics_b_overall["inference_time_seconds"] = t_inference_b_total
    metrics_b_overall["throughput_flows_per_sec"] = TOTAL_EXPECTED_ROWS / t_inference_b_total
    metrics_b_overall["latency_us_per_flow"] = (t_inference_b_total / TOTAL_EXPECTED_ROWS) * 1_000_000
    
    overall_df = pd.DataFrame([
        {"model": "Model A (Compact - 14 feats)", **metrics_a_overall},
        {"model": "Model B (Extended - 49 feats)", **metrics_b_overall}
    ])
    overall_csv_path = os.path.join(out_dir, "day2_overall_metrics.csv")
    overall_df.to_csv(overall_csv_path, index=False)
    print(f"Saved: {overall_csv_path}")
    
    # 7. PART 2: PER-FILE EVALUATION
    print("\n" + "=" * 80)
    print("CALCULATING PER-FILE EVALUATION METRICS (7 FILES)...")
    print("=" * 80)
    
    per_file_records = []
    for fname, (s_idx, e_idx) in file_slices.items():
        y_f_true = y_true_global[s_idx:e_idx]
        y_f_prob_a = y_prob_a_global[s_idx:e_idx]
        y_f_prob_b = y_prob_b_global[s_idx:e_idx]
        y_f_pred_a = y_pred_a_global[s_idx:e_idx]
        y_f_pred_b = y_pred_b_global[s_idx:e_idx]
        
        n_total = len(y_f_true)
        n_benign = int((y_f_true == 0).sum())
        n_attack = int((y_f_true == 1).sum())
        
        # Model A file metrics
        cm_fa = confusion_matrix(y_f_true, y_f_pred_a, labels=[0, 1])
        tn_fa, fp_fa, fn_fa, tp_fa = cm_fa.ravel()
        m_fa = compute_metrics_from_counts(tp_fa, tn_fa, fp_fa, fn_fa, y_f_true, y_f_prob_a)
        
        # Model B file metrics
        cm_fb = confusion_matrix(y_f_true, y_f_pred_b, labels=[0, 1])
        tn_fb, fp_fb, fn_fb, tp_fb = cm_fb.ravel()
        m_fb = compute_metrics_from_counts(tp_fb, tn_fb, fp_fb, fn_fb, y_f_true, y_f_prob_b)
        
        per_file_records.append({
            "file_name": fname,
            "total_flows": n_total,
            "benign_flows": n_benign,
            "attack_flows": n_attack,
            "model_A_tp": m_fa["tp"],
            "model_A_fn": m_fa["fn"],
            "model_A_tn": m_fa["tn"],
            "model_A_fp": m_fa["fp"],
            "model_A_recall": m_fa["recall"],
            "model_A_specificity": m_fa["specificity"],
            "model_A_fpr": m_fa["false_positive_rate"],
            "model_A_precision": m_fa["precision"],
            "model_A_f1": m_fa["f1_score"],
            "model_A_pr_auc": m_fa["pr_auc"],
            "model_A_roc_auc": m_fa["roc_auc"],
            "model_B_tp": m_fb["tp"],
            "model_B_fn": m_fb["fn"],
            "model_B_tn": m_fb["tn"],
            "model_B_fp": m_fb["fp"],
            "model_B_recall": m_fb["recall"],
            "model_B_specificity": m_fb["specificity"],
            "model_B_fpr": m_fb["false_positive_rate"],
            "model_B_precision": m_fb["precision"],
            "model_B_f1": m_fb["f1_score"],
            "model_B_pr_auc": m_fb["pr_auc"],
            "model_B_roc_auc": m_fb["roc_auc"]
        })
        print(f"  {fname:<16} | A: Rec={m_fa['recall']*100:6.2f}%, Spec={m_fa['specificity']*100:6.2f}%, F1={m_fa['f1_score']:6.4f} | "
              f"B: Rec={m_fb['recall']*100:6.2f}%, Spec={m_fb['specificity']*100:6.2f}%, F1={m_fb['f1_score']:6.4f}")
              
    per_file_df = pd.DataFrame(per_file_records)
    per_file_csv_path = os.path.join(out_dir, "day2_per_file_metrics.csv")
    per_file_df.to_csv(per_file_csv_path, index=False)
    print(f"Saved: {per_file_csv_path}")
    
    # 8. PART 3: PER-ATTACK-CATEGORY EVALUATION
    print("\n" + "=" * 80)
    print("CALCULATING PER-ATTACK-CATEGORY EVALUATION METRICS...")
    print("=" * 80)
    
    unique_codes = sorted(list(np.unique(attack_labels_arr)))
    print(f"Unique source attack labels ({len(unique_codes)}): {[INV_LABEL_MAP[c] for c in unique_codes]}")
    
    per_attack_records = []
    for code in unique_codes:
        label_str = INV_LABEL_MAP[code]
        mask = (attack_labels_arr == code)
        n_samples = int(mask.sum())
        y_cat_true = y_true_global[mask]
        y_cat_pred_a = y_pred_a_global[mask]
        y_cat_pred_b = y_pred_b_global[mask]
        
        is_attack = (label_str != "BENIGN")
        
        if is_attack:
            # Positive class: we want to know TP (pred==1) and FN (pred==0)
            tp_a_cat = int((y_cat_pred_a == 1).sum())
            fn_a_cat = int((y_cat_pred_a == 0).sum())
            rec_a_cat = tp_a_cat / n_samples if n_samples > 0 else 0.0
            
            tp_b_cat = int((y_cat_pred_b == 1).sum())
            fn_b_cat = int((y_cat_pred_b == 0).sum())
            rec_b_cat = tp_b_cat / n_samples if n_samples > 0 else 0.0
            
            per_attack_records.append({
                "attack_category": label_str,
                "traffic_type": "Attack",
                "sample_count": n_samples,
                "model_A_tp_or_tn": tp_a_cat,
                "model_A_fp_or_fn": fn_a_cat,
                "model_A_metric_name": "Recall (Detection Rate)",
                "model_A_metric_value": float(rec_a_cat),
                "model_B_tp_or_tn": tp_b_cat,
                "model_B_fp_or_fn": fn_b_cat,
                "model_B_metric_name": "Recall (Detection Rate)",
                "model_B_metric_value": float(rec_b_cat),
                "is_zero_day": (label_str == "Portmap")
            })
            print(f"  {label_str:<12} (Attack) | Total: {n_samples:>9,} | Model A Recall: {rec_a_cat*100:6.2f}% ({tp_a_cat:,} / {n_samples:,}) | "
                  f"Model B Recall: {rec_b_cat*100:6.2f}% ({tp_b_cat:,} / {n_samples:,}) | Zero-Day: {label_str == 'Portmap'}")
        else:
            # Benign class: we want to know TN (pred==0) and FP (pred==1)
            tn_a_cat = int((y_cat_pred_a == 0).sum())
            fp_a_cat = int((y_cat_pred_a == 1).sum())
            spec_a_cat = tn_a_cat / n_samples if n_samples > 0 else 0.0
            fpr_a_cat = fp_a_cat / n_samples if n_samples > 0 else 0.0
            
            tn_b_cat = int((y_cat_pred_b == 0).sum())
            fp_b_cat = int((y_cat_pred_b == 1).sum())
            spec_b_cat = tn_b_cat / n_samples if n_samples > 0 else 0.0
            fpr_b_cat = fp_b_cat / n_samples if n_samples > 0 else 0.0
            
            per_attack_records.append({
                "attack_category": label_str,
                "traffic_type": "Benign",
                "sample_count": n_samples,
                "model_A_tp_or_tn": tn_a_cat,
                "model_A_fp_or_fn": fp_a_cat,
                "model_A_metric_name": "Specificity (1 - FPR)",
                "model_A_metric_value": float(spec_a_cat),
                "model_B_tp_or_tn": tn_b_cat,
                "model_B_fp_or_fn": fp_b_cat,
                "model_B_metric_name": "Specificity (1 - FPR)",
                "model_B_metric_value": float(spec_b_cat),
                "is_zero_day": False
            })
            print(f"  {label_str:<12} (Benign) | Total: {n_samples:>9,} | Model A Spec: {spec_a_cat*100:6.2f}% (FP={fp_a_cat:,}) | "
                  f"Model B Spec: {spec_b_cat*100:6.2f}% (FP={fp_b_cat:,})")
                  
    per_attack_df = pd.DataFrame(per_attack_records)
    per_attack_csv_path = os.path.join(out_dir, "day2_per_attack_metrics.csv")
    per_attack_df.to_csv(per_attack_csv_path, index=False)
    print(f"Saved: {per_attack_csv_path}")
    
    # 9. PART 4: SUMMARY JSON COMPILATION
    portmap_code = LABEL_MAP["Portmap"]
    portmap_total = int((attack_labels_arr == portmap_code).sum())
    portmap_tp_a = int(((attack_labels_arr == portmap_code) & (y_pred_a_global == 1)).sum())
    portmap_tp_b = int(((attack_labels_arr == portmap_code) & (y_pred_b_global == 1)).sum())
    
    summary_data = {
        "evaluation_name": "Task 9 - Day 2 External Test Dataset Evaluation",
        "dataset": "Official CIC-DDoS2019 Day 2 External Test (CSV-03-11)",
        "capture_date": "2019-03-11",
        "total_records_evaluated": TOTAL_EXPECTED_ROWS,
        "total_benign_records": int((y_true_global == 0).sum()),
        "total_attack_records": int((y_true_global == 1).sum()),
        "threshold": 0.5,
        "model_A": {
            "name": "Model A (Compact)",
            "feature_count": len(feats_a),
            "features": feats_a,
            "overall_metrics": metrics_a_overall
        },
        "model_B": {
            "name": "Model B (Extended)",
            "feature_count": len(feats_b),
            "features": feats_b,
            "overall_metrics": metrics_b_overall
        },
        "per_file_metrics": per_file_records,
        "per_attack_category_metrics": per_attack_records,
        "portmap_zero_day_analysis": {
            "attack": "Portmap",
            "is_in_day1_training": False,
            "total_attack_flows": portmap_total,
            "model_A_detected_tp": portmap_tp_a,
            "model_A_recall": float(portmap_tp_a / portmap_total) if portmap_total > 0 else 0.0,
            "model_B_detected_tp": portmap_tp_b,
            "model_B_recall": float(portmap_tp_b / portmap_total) if portmap_total > 0 else 0.0
        },
        "total_evaluation_elapsed_seconds": time.time() - total_start
    }
    
    summary_json_path = os.path.join(out_dir, "day2_evaluation_summary.json")
    with open(summary_json_path, "w") as f:
        json.dump(summary_data, f, indent=2)
    print(f"Saved: {summary_json_path}")
    
    total_elapsed = time.time() - total_start
    print("\n" + "=" * 80)
    print(f"TASK 9 EVALUATION SUCCESSFULLY COMPLETED IN {total_elapsed:.2f}s ({total_elapsed/60:.2f} min)")
    print(f"Peak RAM: {psutil.virtual_memory().used / (1024**3):.2f} GB")
    print("=" * 80)

if __name__ == "__main__":
    main()
