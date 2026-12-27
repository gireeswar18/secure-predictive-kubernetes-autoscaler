"""
XGBoost Binary DDoS Detection Model Training and Evaluation Script
Task 7B: Train and Evaluate Model A (Compact, 14 features) and Model B (Extended, 49 features)
Strictly independent evaluation on internal test set (test.parquet).
Zero access to dataset/external_test/.
"""

import os
import sys
import time
import json
import psutil
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix
)

def evaluate_predictions(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    # cm: [[TN, FP], [FN, TP]]
    tn, fp, fn, tp = cm.ravel()
    
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    roc_auc = roc_auc_score(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    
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
        "fn": int(fn)
    }

def tune_and_train_model(model_name, feature_list, X_train, y_train, X_val, y_val, X_test, y_test, scale_pos_weight_val):
    print("\n" + "=" * 65)
    print(f"STARTING DEVELOPMENT & EVALUATION FOR {model_name} ({len(feature_list)} FEATURES)")
    print("=" * 65)
    
    # Define hyperparameter grid for validation search
    param_candidates = [
        # Depth 4 variations
        {"max_depth": 4, "learning_rate": 0.1, "min_child_weight": 1, "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 1.0, "reg_alpha": 0.0, "scale_pos_weight": 1.0},
        {"max_depth": 4, "learning_rate": 0.05, "min_child_weight": 3, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 2.0, "reg_alpha": 0.1, "scale_pos_weight": 1.0},
        {"max_depth": 4, "learning_rate": 0.1, "min_child_weight": 1, "subsample": 0.8, "colsample_bytree": 1.0, "reg_lambda": 1.0, "reg_alpha": 0.0, "scale_pos_weight": scale_pos_weight_val},
        # Depth 6 variations (standard sweet spot)
        {"max_depth": 6, "learning_rate": 0.1, "min_child_weight": 1, "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 1.0, "reg_alpha": 0.0, "scale_pos_weight": 1.0},
        {"max_depth": 6, "learning_rate": 0.05, "min_child_weight": 1, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "reg_alpha": 0.0, "scale_pos_weight": 1.0},
        {"max_depth": 6, "learning_rate": 0.1, "min_child_weight": 5, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 5.0, "reg_alpha": 0.1, "scale_pos_weight": 1.0},
        {"max_depth": 6, "learning_rate": 0.05, "min_child_weight": 3, "subsample": 1.0, "colsample_bytree": 0.8, "reg_lambda": 2.0, "reg_alpha": 0.0, "scale_pos_weight": scale_pos_weight_val},
        {"max_depth": 6, "learning_rate": 0.1, "min_child_weight": 1, "subsample": 0.8, "colsample_bytree": 1.0, "reg_lambda": 2.0, "reg_alpha": 0.1, "scale_pos_weight": scale_pos_weight_val},
        # Depth 8 variations (deeper interaction capture)
        {"max_depth": 8, "learning_rate": 0.05, "min_child_weight": 3, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 2.0, "reg_alpha": 0.1, "scale_pos_weight": 1.0},
        {"max_depth": 8, "learning_rate": 0.1, "min_child_weight": 5, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 5.0, "reg_alpha": 0.0, "scale_pos_weight": 1.0},
        {"max_depth": 8, "learning_rate": 0.05, "min_child_weight": 1, "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 1.0, "reg_alpha": 0.0, "scale_pos_weight": scale_pos_weight_val},
        {"max_depth": 8, "learning_rate": 0.1, "min_child_weight": 3, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 2.0, "reg_alpha": 0.1, "scale_pos_weight": scale_pos_weight_val}
    ]
    
    print(f"Evaluating {len(param_candidates)} hyperparameter configurations on validation set...")
    tuning_results = []
    
    for i, p in enumerate(param_candidates, 1):
        t_start = time.time()
        clf = xgb.XGBClassifier(
            n_estimators=300,
            max_depth=p["max_depth"],
            learning_rate=p["learning_rate"],
            min_child_weight=p["min_child_weight"],
            subsample=p["subsample"],
            colsample_bytree=p["colsample_bytree"],
            reg_lambda=p["reg_lambda"],
            reg_alpha=p["reg_alpha"],
            scale_pos_weight=p["scale_pos_weight"],
            objective="binary:logistic",
            tree_method="hist",
            device="cpu",
            n_jobs=4,
            random_state=42,
            early_stopping_rounds=20,
            eval_metric=["logloss", "aucpr"]
        )
        
        clf.fit(X_train[feature_list], y_train, eval_set=[(X_val[feature_list], y_val)], verbose=False)
        val_prob = clf.predict_proba(X_val[feature_list])[:, 1]
        val_metrics = evaluate_predictions(y_val, val_prob)
        elapsed = time.time() - t_start
        
        tuning_results.append({
            "config_id": i,
            "params": p,
            "best_iteration": clf.best_iteration,
            "val_f1": val_metrics["f1_score"],
            "val_pr_auc": val_metrics["pr_auc"],
            "val_roc_auc": val_metrics["roc_auc"],
            "val_fpr": val_metrics["false_positive_rate"],
            "val_logloss": float(clf.best_score),
            "tuning_time_sec": elapsed
        })
        print(f"  Config {i:02d}: Depth={p['max_depth']}, lr={p['learning_rate']}, spw={p['scale_pos_weight']:.2f} -> Val F1={val_metrics['f1_score']:.6f}, PR-AUC={val_metrics['pr_auc']:.6f}, FPR={val_metrics['false_positive_rate']:.6f} ({elapsed:.1f}s, Best Iter={clf.best_iteration})")
        
    # Select best config by Validation F1-score (and PR-AUC as tie-breaker)
    tuning_df = pd.DataFrame(tuning_results)
    best_config_row = tuning_df.sort_values(by=["val_f1", "val_pr_auc"], ascending=[False, False]).iloc[0]
    best_params = best_config_row["params"]
    print(f"\nOptimal Configuration Selected: Config {best_config_row['config_id']}")
    print(f"  Hyperparameters: {best_params}")
    print(f"  Validation Performance: F1={best_config_row['val_f1']:.6f}, PR-AUC={best_config_row['val_pr_auc']:.6f}, FPR={best_config_row['val_fpr']:.6f}")

    # Train final model on training set with selected best hyperparameters
    print(f"\nTraining final {model_name} model with best hyperparameters...")
    t_train_start = time.time()
    best_clf = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=best_params["max_depth"],
        learning_rate=best_params["learning_rate"],
        min_child_weight=best_params["min_child_weight"],
        subsample=best_params["subsample"],
        colsample_bytree=best_params["colsample_bytree"],
        reg_lambda=best_params["reg_lambda"],
        reg_alpha=best_params["reg_alpha"],
        scale_pos_weight=best_params["scale_pos_weight"],
        objective="binary:logistic",
        tree_method="hist",
        device="cpu",
        n_jobs=4,
        random_state=42,
        early_stopping_rounds=20,
        eval_metric=["logloss", "aucpr"]
    )
    best_clf.fit(X_train[feature_list], y_train, eval_set=[(X_val[feature_list], y_val)], verbose=False)
    training_time_sec = time.time() - t_train_start
    print(f"Final training completed in {training_time_sec:.2f} seconds. (Optimal trees: {best_clf.best_iteration})")

    # Evaluate on Internal Test Dataset (test.parquet)
    print(f"Evaluating {model_name} on independent test set ({len(X_test):,} rows)...")
    t_pred_start = time.time()
    test_probs = best_clf.predict_proba(X_test[feature_list])[:, 1]
    prediction_time_sec = time.time() - t_pred_start
    pred_time_per_sample_us = (prediction_time_sec / len(X_test)) * 1_000_000
    print(f"Test inference completed in {prediction_time_sec:.3f} seconds ({pred_time_per_sample_us:.2f} microseconds per flow).")

    test_metrics = evaluate_predictions(y_test, test_probs)
    test_metrics["training_time_seconds"] = float(training_time_sec)
    test_metrics["prediction_time_seconds"] = float(prediction_time_sec)
    test_metrics["prediction_time_per_sample_us"] = float(pred_time_per_sample_us)
    test_metrics["optimal_tree_count"] = int(best_clf.best_iteration)

    # Feature Importance analysis
    booster = best_clf.get_booster()
    score_gain = booster.get_score(importance_type="gain")
    score_weight = booster.get_score(importance_type="weight")
    score_cover = booster.get_score(importance_type="cover")

    importance_list = []
    for f in feature_list:
        importance_list.append({
            "feature": f,
            "gain": float(score_gain.get(f, 0.0)),
            "weight": int(score_weight.get(f, 0)),
            "cover": float(score_cover.get(f, 0.0))
        })
    importance_df = pd.DataFrame(importance_list).sort_values(by="gain", ascending=False).reset_index(drop=True)

    return best_clf, best_params, tuning_results, test_metrics, importance_df

def main():
    total_start = time.time()
    print("=" * 70)
    print("TASK 7B: XGBOOST BINARY DDOS DETECTION TRAINING & EVALUATION")
    print("=" * 70)

    # 1. LOAD SPLITS
    print("Loading verified dataset splits from dataset/splits/...")
    train_df = pd.read_parquet("dataset/splits/train.parquet")
    val_df = pd.read_parquet("dataset/splits/validation.parquet")
    test_df = pd.read_parquet("dataset/splits/test.parquet")

    print(f"  - Train records:      {len(train_df):,} rows")
    print(f"  - Validation records: {len(val_df):,} rows")
    print(f"  - Test records:       {len(test_df):,} rows")

    # 2. LOAD FEATURE CONFIGS
    with open("outputs/features/model_A_compact_features.json") as f:
        conf_a = json.load(f)
    with open("outputs/features/model_B_extended_features.json") as f:
        conf_b = json.load(f)

    feats_a = conf_a["features"]
    feats_b = conf_b["features"]
    print(f"  - Model A features:   {len(feats_a)}")
    print(f"  - Model B features:   {len(feats_b)}")

    # Calculate scale_pos_weight on training data only
    n_train_benign = int((train_df["target_binary"] == 0).sum())
    n_train_attack = int((train_df["target_binary"] == 1).sum())
    scale_pos_weight_val = n_train_benign / n_train_attack
    print(f"  - Training scale_pos_weight: {n_train_benign} / {n_train_attack} = {scale_pos_weight_val:.6f}")

    y_train = train_df["target_binary"].values
    y_val = val_df["target_binary"].values
    y_test = test_df["target_binary"].values

    # Setup model output directory
    output_dir = "outputs/models"
    os.makedirs(output_dir, exist_ok=True)

    # TRAIN & EVALUATE MODEL A
    clf_a, params_a, tuning_a, metrics_a, imp_a = tune_and_train_model(
        "Model A (Compact)", feats_a, train_df, y_train, val_df, y_val, test_df, y_test, scale_pos_weight_val
    )

    # TRAIN & EVALUATE MODEL B
    clf_b, params_b, tuning_b, metrics_b, imp_b = tune_and_train_model(
        "Model B (Extended)", feats_b, train_df, y_train, val_df, y_val, test_df, y_test, scale_pos_weight_val
    )

    # SAVE ARTIFACTS
    print("\n" + "=" * 70)
    print("SAVING MODEL ARTIFACTS TO outputs/models/...")
    print("=" * 70)

    # Save models in JSON format
    model_a_path = os.path.join(output_dir, "model_A_best.json")
    model_b_path = os.path.join(output_dir, "model_B_best.json")
    clf_a.save_model(model_a_path)
    clf_b.save_model(model_b_path)
    print(f"Saved Model A: {model_a_path}")
    print(f"Saved Model B: {model_b_path}")

    # Save hyperparameters
    with open(os.path.join(output_dir, "model_A_hyperparameters.json"), "w") as f:
        json.dump({"model": "Model A (Compact)", "features_count": len(feats_a), "best_params": params_a}, f, indent=2)
    with open(os.path.join(output_dir, "model_B_hyperparameters.json"), "w") as f:
        json.dump({"model": "Model B (Extended)", "features_count": len(feats_b), "best_params": params_b}, f, indent=2)

    # Save evaluation metrics
    with open(os.path.join(output_dir, "model_A_evaluation_metrics.json"), "w") as f:
        json.dump(metrics_a, f, indent=2)
    with open(os.path.join(output_dir, "model_B_evaluation_metrics.json"), "w") as f:
        json.dump(metrics_b, f, indent=2)

    # Save feature importances
    with open(os.path.join(output_dir, "model_A_feature_importances.json"), "w") as f:
        json.dump(imp_a.to_dict(orient="records"), f, indent=2)
    with open(os.path.join(output_dir, "model_B_feature_importances.json"), "w") as f:
        json.dump(imp_b.to_dict(orient="records"), f, indent=2)

    # Save training summary
    summary_data = {
        "task": "Task 7B - XGBoost Binary DDoS Detection Training and Evaluation",
        "dataset_split": "dataset/splits/ (train=309,611, val=66,345, test=66,346)",
        "random_seed": 42,
        "objective": "binary:logistic",
        "tree_method": "hist",
        "device": "cpu",
        "model_A": {
            "feature_count": len(feats_a),
            "features": feats_a,
            "best_hyperparameters": params_a,
            "test_metrics": metrics_a
        },
        "model_B": {
            "feature_count": len(feats_b),
            "features": feats_b,
            "best_hyperparameters": params_b,
            "test_metrics": metrics_b
        },
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    with open(os.path.join(output_dir, "training_summary.json"), "w") as f:
        json.dump(summary_data, f, indent=2)
    print("Saved training summary: outputs/models/training_summary.json")

    total_elapsed = time.time() - total_start
    peak_ram = psutil.virtual_memory().used / (1024 ** 3)
    print(f"\nALL TRAINING & EVALUATION COMPLETED in {total_elapsed:.2f}s | Peak RAM: {peak_ram:.2f} GB")

if __name__ == "__main__":
    main()
