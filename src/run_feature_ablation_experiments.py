"""
Task 11: Controlled Feature Ablation and Generalizable XGBoost Model Development
Experiments:
  - Exp 1: Existing Model B (49 features)
  - Exp 2: Model B without min_seg_size_forward (48 features)
  - Exp 3: Model B without Fwd Header Length (48 features)
  - Exp 4: Model B without both features (47 features)
  - Baseline: Model A (14 features)

Strict Protocol:
  - Training strictly on Day 1 train.parquet (309,611 rows)
  - Validation tuning and early stopping on Day 1 validation.parquet (66,345 rows)
  - Evaluation strictly on untouched test.parquet and Day 2 external test (20,364,525 rows)
  - Fixed decision threshold = 0.50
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
    roc_auc_score, average_precision_score, confusion_matrix, log_loss
)

RANDOM_SEED = 42
TOTAL_DAY2_ROWS = 20_364_525
DAY2_FILES = [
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

def evaluate_predictions(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    
    total = len(y_true)
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    
    roc_auc = float("nan")
    pr_auc = float("nan")
    loss = float("nan")
    if len(np.unique(y_true)) > 1:
        try:
            roc_auc = float(roc_auc_score(y_true, y_prob))
            pr_auc = float(average_precision_score(y_true, y_prob))
            # Clip for log_loss
            p_clipped = np.clip(y_prob, 1e-7, 1 - 1e-7)
            loss = float(log_loss(y_true, p_clipped))
        except Exception as e:
            pass
            
    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "specificity": spec,
        "false_positive_rate": fpr,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "log_loss": loss,
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "total": int(total)
    }

def train_ablation_model(exp_name, feature_list, train_df, y_train, val_df, y_val):
    print(f"\n--- Training {exp_name} ({len(feature_list)} features) ---")
    
    param_candidates = [
        {"max_depth": 4, "learning_rate": 0.1, "min_child_weight": 1, "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 1.0, "reg_alpha": 0.0},
        {"max_depth": 4, "learning_rate": 0.05, "min_child_weight": 3, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 2.0, "reg_alpha": 0.1},
        {"max_depth": 6, "learning_rate": 0.1, "min_child_weight": 1, "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 1.0, "reg_alpha": 0.0},
        {"max_depth": 6, "learning_rate": 0.05, "min_child_weight": 3, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "reg_alpha": 0.0}
    ]
    
    best_clf = None
    best_params = None
    best_val_prauc = -1.0
    best_val_metrics = None
    tuning_log = []
    
    for i, p in enumerate(param_candidates, 1):
        t0 = time.time()
        clf = xgb.XGBClassifier(
            n_estimators=300,
            max_depth=p["max_depth"],
            learning_rate=p["learning_rate"],
            min_child_weight=p["min_child_weight"],
            subsample=p["subsample"],
            colsample_bytree=p["colsample_bytree"],
            reg_lambda=p["reg_lambda"],
            reg_alpha=p["reg_alpha"],
            objective="binary:logistic",
            tree_method="hist",
            device="cpu",
            n_jobs=4,
            random_state=RANDOM_SEED,
            early_stopping_rounds=20,
            eval_metric=["logloss", "aucpr"]
        )
        
        clf.fit(
            train_df[feature_list], y_train,
            eval_set=[(val_df[feature_list], y_val)],
            verbose=False
        )
        
        val_probs = clf.predict_proba(val_df[feature_list])[:, 1]
        val_m = evaluate_predictions(y_val, val_probs)
        elapsed = time.time() - t0
        
        log_entry = {
            "config_idx": i,
            "params": p,
            "best_iteration": int(clf.best_iteration),
            "val_f1": val_m["f1_score"],
            "val_prauc": val_m["pr_auc"],
            "val_rocauc": val_m["roc_auc"],
            "val_logloss": val_m["log_loss"],
            "val_fpr": val_m["false_positive_rate"],
            "val_recall": val_m["recall"],
            "val_specificity": val_m["specificity"],
            "time_sec": elapsed
        }
        tuning_log.append(log_entry)
        print(f"  Candidate {i} (depth={p['max_depth']}, lr={p['learning_rate']}): "
              f"Val PR-AUC={val_m['pr_auc']:.6f}, Val F1={val_m['f1_score']:.6f}, "
              f"Val FPR={val_m['false_positive_rate']*100:.3f}%, Trees={clf.best_iteration} ({elapsed:.1f}s)")
              
        # Primary selection: Val PR-AUC, then F1
        if val_m["pr_auc"] > best_val_prauc:
            best_val_prauc = val_m["pr_auc"]
            best_clf = clf
            best_params = p
            best_val_metrics = val_m
            
    print(f"  Selected best candidate: depth={best_params['max_depth']}, lr={best_params['learning_rate']} "
          f"with {best_clf.best_iteration} trees.")
          
    # Train metrics on Day 1 training set (using best model)
    train_probs = best_clf.predict_proba(train_df[feature_list])[:, 1]
    train_m = evaluate_predictions(y_train, train_probs)
    
    # Feature importance concentration
    booster = best_clf.get_booster()
    score_gain = booster.get_score(importance_type="gain")
    sorted_gain = sorted(score_gain.values(), reverse=True)
    total_gain = sum(sorted_gain) if sum(sorted_gain) > 0 else 1.0
    top5_gain_ratio = sum(sorted_gain[:5]) / total_gain if len(sorted_gain) >= 5 else 1.0
    
    overfitting_analysis = {
        "model_name": exp_name,
        "feature_count": len(feature_list),
        "best_iteration": int(best_clf.best_iteration),
        "train_f1": train_m["f1_score"],
        "val_f1": best_val_metrics["f1_score"],
        "delta_f1": train_m["f1_score"] - best_val_metrics["f1_score"],
        "train_prauc": train_m["pr_auc"],
        "val_prauc": best_val_metrics["pr_auc"],
        "delta_prauc": train_m["pr_auc"] - best_val_metrics["pr_auc"],
        "train_rocauc": train_m["roc_auc"],
        "val_rocauc": best_val_metrics["roc_auc"],
        "delta_rocauc": train_m["roc_auc"] - best_val_metrics["roc_auc"],
        "train_loss": train_m["log_loss"],
        "val_loss": best_val_metrics["log_loss"],
        "delta_loss": best_val_metrics["log_loss"] - train_m["log_loss"],
        "top5_feature_gain_ratio": float(top5_gain_ratio)
    }
    
    return best_clf, best_params, tuning_log, train_m, best_val_metrics, overfitting_analysis

def main():
    start_time = time.time()
    print("=" * 80)
    print("TASK 11: CONTROLLED FEATURE ABLATION EXPERIMENTS")
    print("=" * 80)
    
    out_dir = "outputs/experiments/feature_ablation"
    os.makedirs(out_dir, exist_ok=True)
    
    # 1. Load Feature Configurations
    with open("outputs/features/model_A_compact_features.json") as f:
        feats_a = json.load(f)["features"]
    with open("outputs/features/model_B_extended_features.json") as f:
        feats_b = json.load(f)["features"]
        
    feats_exp1 = list(feats_b) # 49 features
    feats_exp2 = [f for f in feats_b if f != "min_seg_size_forward"] # 48 features
    feats_exp3 = [f for f in feats_b if f != "Fwd Header Length"] # 48 features
    feats_exp4 = [f for f in feats_b if f not in ("min_seg_size_forward", "Fwd Header Length")] # 47 features
    
    experiments_def = {
        "Exp1_ModelB_49": {
            "title": "Experiment 1: Model B Baseline (49 features)",
            "features": feats_exp1,
            "filename": "exp1_features_49.json",
            "model_file": "exp1_model_b_baseline.json"
        },
        "Exp2_NoMinSeg_48": {
            "title": "Experiment 2: Model B without min_seg_size_forward (48 features)",
            "features": feats_exp2,
            "filename": "exp2_features_48_no_min_seg.json",
            "model_file": "exp2_model_no_min_seg.json"
        },
        "Exp3_NoFwdHdr_48": {
            "title": "Experiment 3: Model B without Fwd Header Length (48 features)",
            "features": feats_exp3,
            "filename": "exp3_features_48_no_fwd_hdr.json",
            "model_file": "exp3_model_no_fwd_hdr.json"
        },
        "Exp4_NoBoth_47": {
            "title": "Experiment 4: Model B without both features (47 features)",
            "features": feats_exp4,
            "filename": "exp4_features_47_no_both.json",
            "model_file": "exp4_model_no_both.json"
        }
    }
    
    # Save feature configurations
    for k, exp in experiments_def.items():
        feat_path = os.path.join(out_dir, exp["filename"])
        with open(feat_path, "w") as f:
            json.dump({
                "experiment_name": exp["title"],
                "feature_count": len(exp["features"]),
                "features": exp["features"],
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S")
            }, f, indent=2)
            
    # 2. Load Day 1 Splits
    print("\nLoading Day 1 dataset partitions...")
    train_df = pd.read_parquet("dataset/splits/train.parquet")
    val_df = pd.read_parquet("dataset/splits/validation.parquet")
    test_df = pd.read_parquet("dataset/splits/test.parquet")
    
    y_train = train_df["target_binary"].values
    y_val = val_df["target_binary"].values
    y_test = test_df["target_binary"].values
    print(f"  - Train:      {len(train_df):,} records ({int((y_train==0).sum())} Benign, {int((y_train==1).sum())} Attack)")
    print(f"  - Validation: {len(val_df):,} records ({int((y_val==0).sum())} Benign, {int((y_val==1).sum())} Attack)")
    print(f"  - Test:       {len(test_df):,} records ({int((y_test==0).sum())} Benign, {int((y_test==1).sum())} Attack)")
    
    # 3. Train and Validate Ablation Models
    print("\n" + "=" * 80)
    print("STEP 3: EXECUTING FEATURE ABLATION TRAINING PROTOCOL")
    print("=" * 80)
    
    trained_models = {}
    train_metrics_all = []
    val_metrics_all = []
    overfitting_all = []
    
    for k, exp in experiments_def.items():
        clf, params, tuning_log, tr_m, val_m, overfit = train_ablation_model(
            k, exp["features"], train_df, y_train, val_df, y_val
        )
        trained_models[k] = clf
        
        # Save model
        m_path = os.path.join(out_dir, exp["model_file"])
        clf.save_model(m_path)
        
        # Save hyperparameters
        p_path = os.path.join(out_dir, f"{k}_hyperparameters.json")
        with open(p_path, "w") as f:
            json.dump({"experiment": exp["title"], "best_params": params, "tuning_log": tuning_log}, f, indent=2)
            
        train_metrics_all.append({"model": k, **tr_m})
        val_metrics_all.append({"model": k, **val_m})
        overfitting_all.append(overfit)
        
    # Also evaluate baseline Model A and existing Model B on validation for full comparison
    clf_a = xgb.XGBClassifier()
    clf_a.load_model("outputs/models/model_A_best.json")
    prob_a_val = clf_a.predict_proba(val_df[feats_a])[:, 1]
    prob_a_tr = clf_a.predict_proba(train_df[feats_a])[:, 1]
    m_a_val = evaluate_predictions(y_val, prob_a_val)
    m_a_tr = evaluate_predictions(y_train, prob_a_tr)
    
    train_metrics_all.append({"model": "Baseline_ModelA_14", **m_a_tr})
    val_metrics_all.append({"model": "Baseline_ModelA_14", **m_a_val})
    overfitting_all.append({
        "model_name": "Baseline_ModelA_14",
        "feature_count": 14,
        "best_iteration": int(clf_a.best_iteration) if hasattr(clf_a, "best_iteration") else 229,
        "train_f1": m_a_tr["f1_score"],
        "val_f1": m_a_val["f1_score"],
        "delta_f1": m_a_tr["f1_score"] - m_a_val["f1_score"],
        "train_prauc": m_a_tr["pr_auc"],
        "val_prauc": m_a_val["pr_auc"],
        "delta_prauc": m_a_tr["pr_auc"] - m_a_val["pr_auc"],
        "train_rocauc": m_a_tr["roc_auc"],
        "val_rocauc": m_a_val["roc_auc"],
        "delta_rocauc": m_a_tr["roc_auc"] - m_a_val["roc_auc"],
        "train_loss": m_a_tr["log_loss"],
        "val_loss": m_a_val["log_loss"],
        "delta_loss": m_a_val["log_loss"] - m_a_tr["log_loss"],
        "top5_feature_gain_ratio": 0.658 # from Task 7B
    })
    
    # Save training and validation comparison
    val_comp_df = pd.DataFrame(val_metrics_all)
    overfit_df = pd.DataFrame(overfitting_all)
    val_csv_path = os.path.join(out_dir, "ablation_train_val_metrics.csv")
    overfit_df.to_csv(val_csv_path, index=False)
    print(f"\nSaved training-validation overfitting metrics: {val_csv_path}")
    
    # 4. STEP 5: MODEL SELECTION ON VALIDATION DATA
    print("\n" + "=" * 80)
    print("STEP 5: VALIDATION-BASED ABLATION MODEL COMPARISON")
    print("=" * 80)
    print(f"{'Model':<22} | {'Val PR-AUC':<11} | {'Val F1':<9} | {'Val Recall':<10} | {'Val Specificity':<15} | {'Val FPR':<9} | {'Overfit Gap F1':<14}")
    print("-" * 102)
    for row in overfitting_all:
        m_name = row["model_name"]
        vm = next(m for m in val_metrics_all if m["model"] == m_name)
        print(f"{m_name:<22} | {vm['pr_auc']:<11.6f} | {vm['f1_score']:<9.6f} | {vm['recall']*100:<9.3f}% | {vm['specificity']*100:<14.3f}% | {vm['false_positive_rate']*100:<8.3f}% | {row['delta_f1']:<14.6f}")
        
    # Identify winning ablation model on validation data
    exp_candidates = [m for m in val_metrics_all if m["model"].startswith("Exp")]
    best_exp_val = max(exp_candidates, key=lambda x: (x["pr_auc"], x["f1_score"], x["specificity"]))
    winning_model_name = best_exp_val["model"]
    print(f"\n>>> Best experimental configuration selected by validation data: {winning_model_name} <<<")
    
    # 5. STEP 6: FINAL EVALUATION ON UNTOUCHED DAY 1 INTERNAL TEST DATA
    print("\n" + "=" * 80)
    print("STEP 6A: EVALUATION ON DAY 1 INTERNAL TEST DATASET (test.parquet, 66,346 rows)")
    print("=" * 80)
    
    test_eval_list = []
    # Evaluate Model A, Model B, and all 4 experiments
    models_to_test = {
        "Baseline_ModelA_14": (clf_a, feats_a),
        **{k: (trained_models[k], experiments_def[k]["features"]) for k in experiments_def}
    }
    
    for m_name, (m_clf, m_feats) in models_to_test.items():
        t0 = time.time()
        probs_test = m_clf.predict_proba(test_df[m_feats])[:, 1]
        m_test = evaluate_predictions(y_test, probs_test)
        elapsed = time.time() - t0
        m_test["inference_time_sec"] = elapsed
        m_test["latency_us"] = (elapsed / len(test_df)) * 1_000_000
        test_eval_list.append({"model": m_name, "feature_count": len(m_feats), **m_test})
        print(f"  {m_name:<22} | Acc: {m_test['accuracy']*100:6.3f}% | Rec: {m_test['recall']*100:6.3f}% | "
              f"Spec: {m_test['specificity']*100:6.3f}% | F1: {m_test['f1_score']:6.6f} | PR-AUC: {m_test['pr_auc']:6.6f}")
              
    test_df_results = pd.DataFrame(test_eval_list)
    test_csv_path = os.path.join(out_dir, "ablation_day1_test_metrics.csv")
    test_df_results.to_csv(test_csv_path, index=False)
    print(f"Saved Day 1 test metrics: {test_csv_path}")
    
    # 6. STEP 6B: FINAL EVALUATION ON DAY 2 EXTERNAL TEST DATASET (20,364,525 rows)
    print("\n" + "=" * 80)
    print("STEP 6B: EVALUATION ON DAY 2 EXTERNAL TEST DATASET (20,364,525 rows)")
    print("=" * 80)
    
    # Preallocate prediction arrays for all models to evaluate
    eval_model_names = list(models_to_test.keys())
    print(f"Allocating arrays for {len(eval_model_names)} models across {TOTAL_DAY2_ROWS:,} rows...")
    
    y_true_d2 = np.empty(TOTAL_DAY2_ROWS, dtype=np.uint8)
    probs_d2 = {m: np.empty(TOTAL_DAY2_ROWS, dtype=np.float32) for m in eval_model_names}
    preds_d2 = {m: np.empty(TOTAL_DAY2_ROWS, dtype=np.uint8) for m in eval_model_names}
    attack_labels_d2 = np.empty(TOTAL_DAY2_ROWS, dtype=np.uint8)
    
    file_slices_d2 = {}
    current_idx = 0
    inference_times_d2 = {m: 0.0 for m in eval_model_names}
    
    # Needed columns
    all_needed_cols = sorted(list(set(feats_b))) + ["target_binary", "source_attack_label"]
    
    print("\nStreaming through Day 2 external test files...")
    batch_size = 250_000
    
    for f_idx, fname in enumerate(DAY2_FILES, 1):
        fpath = os.path.join("dataset/external_test", fname)
        file_start_idx = current_idx
        t_file_start = time.time()
        
        pq_file = pq.ParquetFile(fpath)
        file_num_rows = pq_file.metadata.num_rows
        print(f"[{f_idx}/{len(DAY2_FILES)}] Streaming {fname} ({file_num_rows:,} rows)...")
        
        for batch in pq_file.iter_batches(batch_size=batch_size, columns=all_needed_cols):
            b_df = batch.to_pandas()
            b_len = len(b_df)
            end_idx = current_idx + b_len
            
            y_true_d2[current_idx:end_idx] = b_df["target_binary"].values.astype(np.uint8)
            attack_labels_d2[current_idx:end_idx] = b_df["source_attack_label"].map(LABEL_MAP).values.astype(np.uint8)
            
            for m_name, (m_clf, m_feats) in models_to_test.items():
                t0 = time.time()
                p_b = m_clf.predict_proba(b_df[m_feats])[:, 1]
                inference_times_d2[m_name] += (time.time() - t0)
                probs_d2[m_name][current_idx:end_idx] = p_b
                preds_d2[m_name][current_idx:end_idx] = (p_b >= 0.5).astype(np.uint8)
                
            current_idx = end_idx
            
        file_end_idx = current_idx
        file_slices_d2[fname] = (file_start_idx, file_end_idx)
        print(f"    Completed {fname}: {file_num_rows:,} rows in {time.time() - t_file_start:.2f}s "
              f"(RAM: {psutil.virtual_memory().used / (1024**3):.2f} GB)")
              
    assert current_idx == TOTAL_DAY2_ROWS, f"Row count mismatch! {current_idx} vs {TOTAL_DAY2_ROWS}"
    print(f"\nAll 20,364,525 rows evaluated across all {len(eval_model_names)} models!")
    
    # 7. COMPUTE OVERALL DAY 2 METRICS
    print("\nComputing global Day 2 metrics (exact ROC-AUC and PR-AUC)...")
    d2_overall_list = []
    
    for m_name in eval_model_names:
        t0 = time.time()
        cm = confusion_matrix(y_true_d2, preds_d2[m_name], labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        
        acc = float((tp + tn) / TOTAL_DAY2_ROWS)
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        
        roc_auc = float(roc_auc_score(y_true_d2, probs_d2[m_name]))
        pr_auc = float(average_precision_score(y_true_d2, probs_d2[m_name]))
        
        inf_time = inference_times_d2[m_name]
        throughput = TOTAL_DAY2_ROWS / inf_time if inf_time > 0 else 0.0
        latency_us = (inf_time / TOTAL_DAY2_ROWS) * 1_000_000
        
        d2_overall_list.append({
            "model": m_name,
            "feature_count": len(models_to_test[m_name][1]),
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "specificity": spec,
            "false_positive_rate": fpr,
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "tp": int(tp),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "total_benign": int(tn + fp),
            "total_attack": int(tp + fn),
            "inference_time_seconds": inf_time,
            "throughput_flows_per_sec": throughput,
            "latency_us_per_flow": latency_us
        })
        print(f"  {m_name:<22} | Acc: {acc*100:6.3f}% | Rec: {rec*100:6.3f}% | Spec: {spec*100:6.3f}% | "
              f"FPR: {fpr*100:6.3f}% ({fp:,} FPs) | F1: {f1:6.6f} | PR-AUC: {pr_auc:6.6f}")
              
    d2_overall_df = pd.DataFrame(d2_overall_list)
    d2_overall_csv = os.path.join(out_dir, "ablation_day2_overall_metrics.csv")
    d2_overall_df.to_csv(d2_overall_csv, index=False)
    print(f"Saved Day 2 overall metrics: {d2_overall_csv}")
    
    # 8. PER-FILE DAY 2 METRICS
    print("\nComputing per-file Day 2 metrics...")
    per_file_rows = []
    for fname, (s_idx, e_idx) in file_slices_d2.items():
        y_f_true = y_true_d2[s_idx:e_idx]
        n_tot = len(y_f_true)
        n_ben = int((y_f_true == 0).sum())
        n_atk = int((y_f_true == 1).sum())
        
        file_row = {"file_name": fname, "total_flows": n_tot, "benign_flows": n_ben, "attack_flows": n_atk}
        for m_name in eval_model_names:
            y_f_pred = preds_d2[m_name][s_idx:e_idx]
            cm = confusion_matrix(y_f_true, y_f_pred, labels=[0, 1])
            tn, fp, fn, tp = cm.ravel()
            rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
            spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
            fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
            f1 = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
            file_row[f"{m_name}_recall"] = rec
            file_row[f"{m_name}_specificity"] = spec
            file_row[f"{m_name}_fpr"] = fpr
            file_row[f"{m_name}_fp_count"] = int(fp)
            file_row[f"{m_name}_f1"] = f1
        per_file_rows.append(file_row)
        
    per_file_df = pd.DataFrame(per_file_rows)
    per_file_csv = os.path.join(out_dir, "ablation_day2_per_file_metrics.csv")
    per_file_df.to_csv(per_file_csv, index=False)
    print(f"Saved Day 2 per-file metrics: {per_file_csv}")
    
    # 9. PER-ATTACK-CATEGORY DAY 2 RECALL & PORTMAP ZERO-DAY
    print("\nComputing per-attack-category Day 2 recall & Portmap analysis...")
    unique_codes = sorted(list(np.unique(attack_labels_d2)))
    per_attack_rows = []
    
    for code in unique_codes:
        label_str = INV_LABEL_MAP[code]
        mask = (attack_labels_d2 == code)
        n_samples = int(mask.sum())
        is_attack = (label_str != "BENIGN")
        
        row_dict = {
            "category": label_str,
            "traffic_type": "Attack" if is_attack else "Benign",
            "sample_count": n_samples,
            "is_zero_day": (label_str == "Portmap")
        }
        
        for m_name in eval_model_names:
            preds_cat = preds_d2[m_name][mask]
            if is_attack:
                tp_cat = int((preds_cat == 1).sum())
                fn_cat = int((preds_cat == 0).sum())
                rec_cat = tp_cat / n_samples if n_samples > 0 else 0.0
                row_dict[f"{m_name}_detected"] = tp_cat
                row_dict[f"{m_name}_missed"] = fn_cat
                row_dict[f"{m_name}_recall"] = rec_cat
            else:
                tn_cat = int((preds_cat == 0).sum())
                fp_cat = int((preds_cat == 1).sum())
                spec_cat = tn_cat / n_samples if n_samples > 0 else 0.0
                fpr_cat = fp_cat / n_samples if n_samples > 0 else 0.0
                row_dict[f"{m_name}_correct"] = tn_cat
                row_dict[f"{m_name}_fp_count"] = fp_cat
                row_dict[f"{m_name}_specificity"] = spec_cat
                row_dict[f"{m_name}_fpr"] = fpr_cat
                
        per_attack_rows.append(row_dict)
        
    per_attack_df = pd.DataFrame(per_attack_rows)
    per_attack_csv = os.path.join(out_dir, "ablation_day2_per_attack_metrics.csv")
    per_attack_df.to_csv(per_attack_csv, index=False)
    print(f"Saved Day 2 per-attack metrics: {per_attack_csv}")
    
    # 10. COMPILE FINAL COMPARISON SUMMARY TABLE
    print("\n" + "=" * 80)
    print("STEP 10: CONSOLIDATING FINAL COMPARISON TABLE ACROSS ALL BENCHMARKS")
    print("=" * 80)
    
    comparison_summary_rows = []
    portmap_code = LABEL_MAP["Portmap"]
    portmap_mask = (attack_labels_d2 == portmap_code)
    portmap_total = int(portmap_mask.sum())
    
    for m_name in eval_model_names:
        # Validation metrics
        v_m = next(m for m in val_metrics_all if m["model"] == m_name)
        # Test Day 1 metrics
        t_m = next(m for m in test_eval_list if m["model"] == m_name)
        # Day 2 Overall metrics
        d2_m = next(m for m in d2_overall_list if m["model"] == m_name)
        # Portmap recall
        portmap_tp = int((preds_d2[m_name][portmap_mask] == 1).sum())
        portmap_rec = portmap_tp / portmap_total if portmap_total > 0 else 0.0
        # Overfitting gap
        of_info = next(o for o in overfitting_all if o["model_name"] == m_name)
        
        comparison_summary_rows.append({
            "model": m_name,
            "feature_count": len(models_to_test[m_name][1]),
            "val_f1": v_m["f1_score"],
            "val_prauc": v_m["pr_auc"],
            "val_fpr": v_m["false_positive_rate"],
            "day1_test_f1": t_m["f1_score"],
            "day1_test_prauc": t_m["pr_auc"],
            "day1_test_fpr": t_m["false_positive_rate"],
            "day1_test_fp_count": t_m["fp"],
            "day2_ext_f1": d2_m["f1_score"],
            "day2_ext_prauc": d2_m["pr_auc"],
            "day2_ext_recall": d2_m["recall"],
            "day2_ext_specificity": d2_m["specificity"],
            "day2_ext_fpr": d2_m["false_positive_rate"],
            "day2_ext_fp_count": d2_m["fp"],
            "day2_portmap_zero_day_recall": portmap_rec,
            "overfit_gap_delta_f1": of_info["delta_f1"],
            "day2_throughput_fps": d2_m["throughput_flows_per_sec"],
            "day2_latency_us": d2_m["latency_us_per_flow"]
        })
        
    comparison_summary_df = pd.DataFrame(comparison_summary_rows)
    comp_csv_path = os.path.join(out_dir, "ablation_comparison_summary.csv")
    comparison_summary_df.to_csv(comp_csv_path, index=False)
    print(f"Saved final comparison summary: {comp_csv_path}")
    
    # 11. SAVE EXPERIMENT SUMMARY JSON
    exp_summary_data = {
        "experiment_title": "Task 11: Controlled Feature Ablation & Generalizable Model Development",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "winning_validation_model": winning_model_name,
        "ablation_experiments": experiments_def,
        "comparison_table": comparison_summary_rows,
        "total_elapsed_seconds": time.time() - start_time
    }
    summary_json_path = os.path.join(out_dir, "ablation_experiment_summary.json")
    with open(summary_json_path, "w") as f:
        json.dump(exp_summary_data, f, indent=2)
    print(f"Saved experiment summary JSON: {summary_json_path}")
    
    total_elapsed = time.time() - start_time
    print("\n" + "=" * 80)
    print(f"TASK 11 EXPERIMENTS COMPLETED IN {total_elapsed:.2f}s ({total_elapsed/60:.2f} min)")
    print(f"Peak RAM: {psutil.virtual_memory().used / (1024**3):.2f} GB")
    print("=" * 80)

if __name__ == "__main__":
    main()
