"""
Task 10: Day 1 vs Day 2 Distribution Shift and False Positive Analysis Script

Objective:
Investigate why the frozen XGBoost models produce more false positives on the Day 2 external dataset,
particularly why Model B has a higher false-positive rate than Model A.
Strict rules:
- No model modification, no retraining, no threshold tuning (keep 0.5)
- No overwriting existing models or datasets
- Comprehensive statistical distribution shift audit (SMD, KS-statistic, percentiles)
- Detailed FP cohort breakdown (Shared FP, Model A unique FP, Model B unique FP, Shared TN)
- Native TreeSHAP attribution analysis on representative cohorts
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
import scipy.stats as stats
import pyarrow.parquet as pq
import xgboost as xgb

def load_feature_configs():
    with open("outputs/features/model_A_compact_features.json") as f:
        conf_a = json.load(f)
    with open("outputs/features/model_B_extended_features.json") as f:
        conf_b = json.load(f)
    return conf_a["features"], conf_b["features"]

def compute_distribution_stats(s1, s2, feature_name):
    # s1: Day 1 series, s2: Day 2 series
    # Filter out NaNs for statistical calculations
    v1 = s1.dropna().values
    v2 = s2.dropna().values
    
    n1, n2 = len(v1), len(v2)
    nan1, nan2 = int(s1.isna().sum()), int(s2.isna().sum())
    
    mean1 = float(np.mean(v1)) if n1 > 0 else 0.0
    mean2 = float(np.mean(v2)) if n2 > 0 else 0.0
    
    std1 = float(np.std(v1, ddof=1)) if n1 > 1 else 0.0
    std2 = float(np.std(v2, ddof=1)) if n2 > 1 else 0.0
    
    med1 = float(np.median(v1)) if n1 > 0 else 0.0
    med2 = float(np.median(v2)) if n2 > 0 else 0.0
    
    q25_1 = float(np.percentile(v1, 25)) if n1 > 0 else 0.0
    q25_2 = float(np.percentile(v2, 25)) if n2 > 0 else 0.0
    
    q75_1 = float(np.percentile(v1, 75)) if n1 > 0 else 0.0
    q75_2 = float(np.percentile(v2, 75)) if n2 > 0 else 0.0
    
    iqr1 = q75_1 - q25_1
    iqr2 = q75_2 - q25_2
    
    min1 = float(np.min(v1)) if n1 > 0 else 0.0
    min2 = float(np.min(v2)) if n2 > 0 else 0.0
    
    max1 = float(np.max(v1)) if n1 > 0 else 0.0
    max2 = float(np.max(v2)) if n2 > 0 else 0.0
    
    # Standardized Mean Difference (SMD)
    pooled_var = (std1**2 + std2**2) / 2.0
    if pooled_var > 1e-12:
        smd = (mean2 - mean1) / np.sqrt(pooled_var)
    else:
        smd = 0.0
    abs_smd = abs(smd)
    
    # Kolmogorov-Smirnov 2-sample test
    if n1 > 0 and n2 > 0:
        ks_res = stats.ks_2samp(v1, v2)
        ks_stat = float(ks_res.statistic)
        ks_pval = float(ks_res.pvalue)
    else:
        ks_stat = 0.0
        ks_pval = 1.0
        
    return {
        "feature": feature_name,
        "day1_n": n1,
        "day1_nan": nan1,
        "day1_mean": mean1,
        "day1_std": std1,
        "day1_median": med1,
        "day1_q25": q25_1,
        "day1_q75": q75_1,
        "day1_iqr": iqr1,
        "day1_min": min1,
        "day1_max": max1,
        "day2_n": n2,
        "day2_nan": nan2,
        "day2_mean": mean2,
        "day2_std": std2,
        "day2_median": med2,
        "day2_q25": q25_2,
        "day2_q75": q75_2,
        "day2_iqr": iqr2,
        "day2_min": min2,
        "day2_max": max2,
        "smd": float(smd),
        "abs_smd": float(abs_smd),
        "median_shift": float(med2 - med1),
        "ks_stat": float(ks_stat),
        "ks_pvalue": float(ks_pval)
    }

def main():
    start_time = time.time()
    print("=" * 80)
    print("TASK 10: DAY 1 VS DAY 2 DISTRIBUTION SHIFT & FALSE POSITIVE ANALYSIS")
    print("=" * 80)
    
    # Output directory
    out_dir = "outputs/external_test/diagnostics"
    os.makedirs(out_dir, exist_ok=True)
    
    # 1. Load feature configurations
    feats_a, feats_b = load_feature_configs()
    feats_35_extra = [f for f in feats_b if f not in feats_a]
    print(f"Features: Model A = {len(feats_a)}, Model B = {len(feats_b)}, Extra 35 = {len(feats_35_extra)}")
    
    # 2. Load Day 1 Benign Data (from dataset/splits/test.parquet)
    print("\nLoading Day 1 internal test benign samples (dataset/splits/test.parquet)...")
    test_d1 = pd.read_parquet("dataset/splits/test.parquet")
    benign_d1 = test_d1[test_d1["target_binary"] == 0].copy().reset_index(drop=True)
    print(f"  Day 1 Benign records: {len(benign_d1):,}")
    
    # 3. Load Day 2 Benign Data across all 7 capture files
    print("\nLoading Day 2 external test benign samples from all 7 capture files...")
    files = [
        "LDAP.parquet",
        "MSSQL.parquet",
        "NetBIOS.parquet",
        "Portmap.parquet",
        "Syn.parquet",
        "UDP.parquet",
        "UDPLag.parquet"
    ]
    
    d2_dfs = []
    for f in files:
        fpath = os.path.join("dataset/external_test", f)
        tbl = pq.read_table(fpath, filters=[("target_binary", "==", 0)])
        df_f = tbl.to_pandas()
        df_f["day2_source_file"] = f.replace(".parquet", "")
        d2_dfs.append(df_f)
        print(f"  - {f:<18}: {len(df_f):,} benign rows")
        
    benign_d2 = pd.concat(d2_dfs, ignore_index=True)
    print(f"Total Day 2 Benign records loaded: {len(benign_d2):,} (Expected: 56,965)")
    assert len(benign_d2) == 56965, f"Expected 56,965 rows, got {len(benign_d2)}"
    
    # 4. SECTION 2: COMPARE BENIGN TRAFFIC DISTRIBUTIONS
    print("\n" + "=" * 80)
    print("SECTION 2: COMPUTING DISTRIBUTION SHIFT METRICS FOR ALL 49 FEATURES...")
    print("=" * 80)
    
    dist_records = []
    for idx, feat in enumerate(feats_b, 1):
        s1 = benign_d1[feat] if feat in benign_d1.columns else pd.Series([], dtype=float)
        s2 = benign_d2[feat] if feat in benign_d2.columns else pd.Series([], dtype=float)
        
        stat_dict = compute_distribution_stats(s1, s2, feat)
        stat_dict["in_model_A"] = (feat in feats_a)
        stat_dict["is_timing_feature"] = any(t in feat for t in ["IAT", "Duration", "Active", "Idle"])
        dist_records.append(stat_dict)
        
    dist_df = pd.DataFrame(dist_records)
    
    # Save full distribution comparison
    dist_csv_path = os.path.join(out_dir, "benign_distribution_comparison.csv")
    dist_df.to_csv(dist_csv_path, index=False)
    print(f"Saved benign distribution comparison: {dist_csv_path}")
    
    # Identify Top Distribution Shifts
    # Rank by KS statistic (non-parametric eCDF divergence) and abs_smd
    top_ks = dist_df.sort_values(by="ks_stat", ascending=False).reset_index(drop=True)
    top_shifts_path = os.path.join(out_dir, "top_distribution_shifts.csv")
    top_ks.to_csv(top_shifts_path, index=False)
    print(f"Saved top distribution shifts: {top_shifts_path}")
    
    print("\nTOP 10 FEATURES WITH LARGEST DISTRIBUTION SHIFTS (by KS Statistic):")
    print(f"{'Feature':<28} | {'In Model A?':<11} | {'KS Stat':<8} | {'SMD':<8} | {'D1 Median':<10} | {'D2 Median':<10}")
    print("-" * 88)
    for i in range(min(10, len(top_ks))):
        row = top_ks.iloc[i]
        in_a = "Yes (14)" if row["in_model_A"] else "No (Extra 35)"
        print(f"{row['feature']:<28} | {in_a:<11} | {row['ks_stat']:<8.4f} | {row['smd']:<8.4f} | {row['day1_median']:<10.2f} | {row['day2_median']:<10.2f}")
        
    # 5. SECTION 3: GENERATE MODEL PREDICTIONS ON DAY 2 BENIGN DATA
    print("\n" + "=" * 80)
    print("SECTION 3: EXTRACTING FALSE POSITIVE COHORTS FROM DAY 2 BENIGN FLOWS...")
    print("=" * 80)
    
    # Load Frozen Models
    clf_a = xgb.XGBClassifier(n_jobs=4)
    clf_a.load_model("outputs/models/model_A_best.json")
    clf_b = xgb.XGBClassifier(n_jobs=4)
    clf_b.load_model("outputs/models/model_B_best.json")
    
    print("Running frozen models on Day 2 benign flows...")
    prob_a = clf_a.predict_proba(benign_d2[feats_a])[:, 1]
    prob_b = clf_b.predict_proba(benign_d2[feats_b])[:, 1]
    
    benign_d2["prob_A"] = prob_a
    benign_d2["prob_B"] = prob_b
    benign_d2["pred_A"] = (prob_a >= 0.5).astype(int)
    benign_d2["pred_B"] = (prob_b >= 0.5).astype(int)
    
    fp_a_mask = (benign_d2["pred_A"] == 1)
    fp_b_mask = (benign_d2["pred_B"] == 1)
    
    # Cohorts
    shared_tn_mask = (~fp_a_mask) & (~fp_b_mask)
    shared_fp_mask = fp_a_mask & fp_b_mask
    unique_a_fp_mask = fp_a_mask & (~fp_b_mask)
    unique_b_fp_mask = (~fp_a_mask) & fp_b_mask
    
    n_total_benign = len(benign_d2)
    n_fp_a = int(fp_a_mask.sum())
    n_fp_b = int(fp_b_mask.sum())
    n_shared_tn = int(shared_tn_mask.sum())
    n_shared_fp = int(shared_fp_mask.sum())
    n_unique_a = int(unique_a_fp_mask.sum())
    n_unique_b = int(unique_b_fp_mask.sum())
    
    print(f"\nCohort Breakdown across all {n_total_benign:,} Day 2 Benign Flows:")
    print(f"  - Total Model A False Positives: {n_fp_a:>5,} ({n_fp_a/n_total_benign*100:6.3f}%) [Task 9 verified: 1,018]")
    print(f"  - Total Model B False Positives: {n_fp_b:>5,} ({n_fp_b/n_total_benign*100:6.3f}%) [Task 9 verified: 2,469]")
    print(f"  - Shared True Negatives (Both Benign): {n_shared_tn:>5,} ({n_shared_tn/n_total_benign*100:6.3f}%)")
    print(f"  - Shared False Positives (Both Attack): {n_shared_fp:>5,} ({n_shared_fp/n_total_benign*100:6.3f}%)")
    print(f"  - Unique to Model A (A=Attack, B=Benign): {n_unique_a:>5,} ({n_unique_a/n_total_benign*100:6.3f}%)")
    print(f"  - Unique to Model B (B=Attack, A=Benign): {n_unique_b:>5,} ({n_unique_b/n_total_benign*100:6.3f}%)")
    
    benign_d2["cohort"] = "Shared_TN"
    benign_d2.loc[shared_fp_mask, "cohort"] = "Shared_FP"
    benign_d2.loc[unique_a_fp_mask, "cohort"] = "Model_A_Unique_FP"
    benign_d2.loc[unique_b_fp_mask, "cohort"] = "Model_B_Unique_FP"
    
    # Save false positive summary
    fp_summary_rows = [
        {"cohort": "Total Day 2 Benign", "count": n_total_benign, "pct": 100.0,
         "mean_prob_A": float(prob_a.mean()), "mean_prob_B": float(prob_b.mean())},
        {"cohort": "Shared True Negatives (A=0, B=0)", "count": n_shared_tn, "pct": n_shared_tn/n_total_benign*100,
         "mean_prob_A": float(prob_a[shared_tn_mask].mean()), "mean_prob_B": float(prob_b[shared_tn_mask].mean())},
        {"cohort": "Model A Total FP (A=1)", "count": n_fp_a, "pct": n_fp_a/n_total_benign*100,
         "mean_prob_A": float(prob_a[fp_a_mask].mean()), "mean_prob_B": float(prob_b[fp_a_mask].mean())},
        {"cohort": "Model B Total FP (B=1)", "count": n_fp_b, "pct": n_fp_b/n_total_benign*100,
         "mean_prob_A": float(prob_a[fp_b_mask].mean()), "mean_prob_B": float(prob_b[fp_b_mask].mean())},
        {"cohort": "Shared False Positives (A=1, B=1)", "count": n_shared_fp, "pct": n_shared_fp/n_total_benign*100,
         "mean_prob_A": float(prob_a[shared_fp_mask].mean()), "mean_prob_B": float(prob_b[shared_fp_mask].mean())},
        {"cohort": "Model A Unique FP (A=1, B=0)", "count": n_unique_a, "pct": n_unique_a/n_total_benign*100,
         "mean_prob_A": float(prob_a[unique_a_fp_mask].mean()), "mean_prob_B": float(prob_b[unique_a_fp_mask].mean())},
        {"cohort": "Model B Unique FP (A=0, B=1)", "count": n_unique_b, "pct": n_unique_b/n_total_benign*100,
         "mean_prob_A": float(prob_a[unique_b_fp_mask].mean()), "mean_prob_B": float(prob_b[unique_b_fp_mask].mean())}
    ]
    fp_summary_df = pd.DataFrame(fp_summary_rows)
    fp_summary_path = os.path.join(out_dir, "false_positive_summary.csv")
    fp_summary_df.to_csv(fp_summary_path, index=False)
    print(f"Saved false positive summary: {fp_summary_path}")
    
    # Capture file breakdown of false positives
    print("\nFalse Positive Distribution Across Day 2 Capture Files:")
    file_fp_table = []
    for f_name in files:
        f_clean = f_name.replace(".parquet", "")
        f_sub = benign_d2[benign_d2["day2_source_file"] == f_clean]
        f_tot = len(f_sub)
        f_fp_a = int((f_sub["pred_A"] == 1).sum())
        f_fp_b = int((f_sub["pred_B"] == 1).sum())
        f_sh_fp = int(((f_sub["pred_A"] == 1) & (f_sub["pred_B"] == 1)).sum())
        f_u_b = int(((f_sub["pred_A"] == 0) & (f_sub["pred_B"] == 1)).sum())
        
        file_fp_table.append({
            "capture_file": f_clean,
            "total_benign": f_tot,
            "model_A_fp": f_fp_a,
            "model_A_fpr_pct": f_fp_a / f_tot * 100 if f_tot > 0 else 0.0,
            "model_B_fp": f_fp_b,
            "model_B_fpr_pct": f_fp_b / f_tot * 100 if f_tot > 0 else 0.0,
            "shared_fp": f_sh_fp,
            "model_B_unique_fp": f_u_b
        })
        print(f"  {f_clean:<12} | Benign: {f_tot:>6,} | A FP: {f_fp_a:>5,} ({f_fp_a/f_tot*100:5.2f}%) | "
              f"B FP: {f_fp_b:>5,} ({f_fp_b/f_tot*100:5.2f}%) | Shared FP: {f_sh_fp:>5,} | B-Only FP: {f_u_b:>5,}")
              
    # 6. SECTION 4: COMPARE MODEL A AND MODEL B FALSE POSITIVES (FOCUS ON B-UNIQUE FPs)
    print("\n" + "=" * 80)
    print("SECTION 4: FEATURE DISTRIBUTION CONTRAST ACROSS COHORTS...")
    print("=" * 80)
    
    # Compare feature medians and means across cohorts:
    # 1. Day 1 Benign
    # 2. Shared TN (Day 2 flows correctly predicted by both)
    # 3. Model B Unique FP (Day 2 flows predicted Benign by A, Attack by B)
    # 4. Shared FP (Day 2 flows predicted Attack by both)
    cohort_stats = []
    
    df_sh_tn = benign_d2[shared_tn_mask]
    df_u_b = benign_d2[unique_b_fp_mask]
    df_sh_fp = benign_d2[shared_fp_mask]
    df_u_a = benign_d2[unique_a_fp_mask]
    
    for feat in feats_b:
        d1_v = benign_d1[feat].dropna().values
        sh_tn_v = df_sh_tn[feat].dropna().values
        u_b_v = df_u_b[feat].dropna().values
        sh_fp_v = df_sh_fp[feat].dropna().values
        
        # KS-test between Model B Unique FP and Shared TN
        if len(u_b_v) > 0 and len(sh_tn_v) > 0:
            ks_b_vs_tn = stats.ks_2samp(u_b_v, sh_tn_v)
            ks_stat_b = float(ks_b_vs_tn.statistic)
        else:
            ks_stat_b = 0.0
            
        # SMD between Model B Unique FP and Shared TN
        m_ub = float(np.mean(u_b_v)) if len(u_b_v) > 0 else 0.0
        m_tn = float(np.mean(sh_tn_v)) if len(sh_tn_v) > 0 else 0.0
        s_ub = float(np.std(u_b_v, ddof=1)) if len(u_b_v) > 1 else 0.0
        s_tn = float(np.std(sh_tn_v, ddof=1)) if len(sh_tn_v) > 1 else 0.0
        p_var = (s_ub**2 + s_tn**2) / 2.0
        smd_ub_vs_tn = (m_ub - m_tn) / np.sqrt(p_var) if p_var > 1e-12 else 0.0
        
        cohort_stats.append({
            "feature": feat,
            "in_model_A": (feat in feats_a),
            "is_timing_feature": any(t in feat for t in ["IAT", "Duration", "Active", "Idle"]),
            "day1_median": float(np.median(d1_v)) if len(d1_v) > 0 else 0.0,
            "shared_tn_median": float(np.median(sh_tn_v)) if len(sh_tn_v) > 0 else 0.0,
            "model_B_unique_fp_median": float(np.median(u_b_v)) if len(u_b_v) > 0 else 0.0,
            "shared_fp_median": float(np.median(sh_fp_v)) if len(sh_fp_v) > 0 else 0.0,
            "day1_mean": float(np.mean(d1_v)) if len(d1_v) > 0 else 0.0,
            "shared_tn_mean": m_tn,
            "model_B_unique_fp_mean": m_ub,
            "shared_fp_mean": float(np.mean(sh_fp_v)) if len(sh_fp_v) > 0 else 0.0,
            "ks_stat_ub_vs_tn": ks_stat_b,
            "smd_ub_vs_tn": float(smd_ub_vs_tn),
            "abs_smd_ub_vs_tn": abs(float(smd_ub_vs_tn))
        })
        
    cohort_stats_df = pd.DataFrame(cohort_stats)
    fp_feat_analysis_path = os.path.join(out_dir, "false_positive_feature_analysis.csv")
    cohort_stats_df.to_csv(fp_feat_analysis_path, index=False)
    print(f"Saved false positive feature analysis: {fp_feat_analysis_path}")
    
    # Sort by largest difference between Model B Unique FP and Shared TN
    top_diff_b = cohort_stats_df.sort_values(by="ks_stat_ub_vs_tn", ascending=False).reset_index(drop=True)
    print("\nTOP 10 FEATURES DISTINGUISHING MODEL B UNIQUE FPs FROM SHARED TNs (by KS Stat):")
    print(f"{'Feature':<28} | {'In Model A?':<11} | {'KS Stat':<8} | {'SMD':<8} | {'TN Median':<10} | {'B-FP Median':<10}")
    print("-" * 88)
    for i in range(min(10, len(top_diff_b))):
        row = top_diff_b.iloc[i]
        in_a = "Yes (14)" if row["in_model_A"] else "No (Extra 35)"
        print(f"{row['feature']:<28} | {in_a:<11} | {row['ks_stat_ub_vs_tn']:<8.4f} | {row['smd_ub_vs_tn']:<8.4f} | {row['shared_tn_median']:<10.2f} | {row['model_B_unique_fp_median']:<10.2f}")
        
    # 7. SECTION 5: FEATURE IMPORTANCE AND NATIVE TreeSHAP ATTRIBUTION ANALYSIS
    print("\n" + "=" * 80)
    print("SECTION 5: FEATURE IMPORTANCE & NATIVE TreeSHAP EXPLANATIONS...")
    print("=" * 80)
    
    # Load training feature importances
    with open("outputs/models/model_A_feature_importances.json") as f:
        imp_a = json.load(f)
    with open("outputs/models/model_B_feature_importances.json") as f:
        imp_b = json.load(f)
        
    print(f"Loaded training feature importances: Model A ({len(imp_a)}), Model B ({len(imp_b)})")
    
    # Perform Native TreeSHAP Analysis on a representative, balanced sample
    # Sample: 300 Shared TNs, 300 Shared FPs, 300 Model B Unique FPs, and all Model A Unique FPs
    np.random.seed(42)
    sample_tn_idx = np.random.choice(df_sh_tn.index, size=min(300, len(df_sh_tn)), replace=False)
    sample_sh_fp_idx = np.random.choice(df_sh_fp.index, size=min(300, len(df_sh_fp)), replace=False)
    sample_ub_idx = np.random.choice(df_u_b.index, size=min(300, len(df_u_b)), replace=False)
    sample_ua_idx = df_u_a.index.values # all of them (usually small)
    
    combined_sample_idx = np.concatenate([sample_tn_idx, sample_sh_fp_idx, sample_ub_idx, sample_ua_idx])
    df_shap_sample = benign_d2.loc[combined_sample_idx].copy().reset_index(drop=True)
    print(f"Selected {len(df_shap_sample)} representative flows for SHAP analysis:")
    print(f"  - Shared TN: {len(sample_tn_idx)}")
    print(f"  - Shared FP: {len(sample_sh_fp_idx)}")
    print(f"  - Model B Unique FP: {len(sample_ub_idx)}")
    print(f"  - Model A Unique FP: {len(sample_ua_idx)}")
    
    # Compute TreeSHAP for Model A
    booster_a = clf_a.get_booster()
    dmat_a = xgb.DMatrix(df_shap_sample[feats_a])
    shap_vals_a = booster_a.predict(dmat_a, pred_contribs=True)
    # shap_vals_a has shape (N, 15): 14 feature contributions + 1 bias term (last column)
    shap_feat_a = shap_vals_a[:, :-1]
    bias_a = float(shap_vals_a[0, -1])
    
    # Compute TreeSHAP for Model B
    booster_b = clf_b.get_booster()
    dmat_b = xgb.DMatrix(df_shap_sample[feats_b])
    shap_vals_b = booster_b.predict(dmat_b, pred_contribs=True)
    shap_feat_b = shap_vals_b[:, :-1]
    bias_b = float(shap_vals_b[0, -1])
    
    print(f"Model A base margin (bias): {bias_a:.4f} (log-odds), Model B base margin (bias): {bias_b:.4f} (log-odds)")
    
    # Mean absolute SHAP per feature for Model B on Model B Unique FPs
    ub_mask_in_sample = (df_shap_sample["cohort"] == "Model_B_Unique_FP")
    shap_b_on_ub = shap_feat_b[ub_mask_in_sample] # shape (300, 49)
    
    mean_abs_shap_b = np.mean(np.abs(shap_b_on_ub), axis=0)
    mean_signed_shap_b = np.mean(shap_b_on_ub, axis=0) # positive means pushes toward attack
    
    shap_b_records = []
    for f_i, feat_name in enumerate(feats_b):
        shap_b_records.append({
            "feature": feat_name,
            "in_model_A": (feat_name in feats_a),
            "is_timing_feature": any(t in feat_name for t in ["IAT", "Duration", "Active", "Idle"]),
            "mean_abs_shap_on_B_unique_FP": float(mean_abs_shap_b[f_i]),
            "mean_signed_shap_on_B_unique_FP": float(mean_signed_shap_b[f_i])
        })
        
    shap_b_df = pd.DataFrame(shap_b_records).sort_values(by="mean_signed_shap_on_B_unique_FP", ascending=False).reset_index(drop=True)
    shap_csv_path = os.path.join(out_dir, "shap_model_B_unique_fp_attribution.csv")
    shap_b_df.to_csv(shap_csv_path, index=False)
    print(f"Saved SHAP attributions for Model B Unique FPs: {shap_csv_path}")
    
    print("\nTOP 10 FEATURES PUSHING MODEL B TOWARD FALSE ATTACK (Positive SHAP Contribution):")
    print(f"{'Feature':<28} | {'In Model A?':<11} | {'Mean Signed SHAP':<16} | {'Mean |SHAP|':<12}")
    print("-" * 75)
    for i in range(min(10, len(shap_b_df))):
        row = shap_b_df.iloc[i]
        in_a = "Yes (14)" if row["in_model_A"] else "No (Extra 35)"
        print(f"{row['feature']:<28} | {in_a:<11} | {row['mean_signed_shap_on_B_unique_FP']:<+16.4f} | {row['mean_abs_shap_on_B_unique_FP']:<12.4f}")
        
    # 8. SECTION 6: COMPILE DIAGNOSTIC FINDINGS JSON
    summary_dict = {
        "task": "Task 10: Day 1 vs Day 2 Distribution Shift & False Positive Analysis",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_day1_benign": len(benign_d1),
        "total_day2_benign": len(benign_d2),
        "false_positive_counts": {
            "model_A_total_fp": n_fp_a,
            "model_A_fpr_pct": float(n_fp_a / n_total_benign * 100),
            "model_B_total_fp": n_fp_b,
            "model_B_fpr_pct": float(n_fp_b / n_total_benign * 100),
            "shared_tn": n_shared_tn,
            "shared_fp": n_shared_fp,
            "model_A_unique_fp": n_unique_a,
            "model_B_unique_fp": n_unique_b
        },
        "file_breakdown": file_fp_table,
        "top_distribution_shifts": top_ks.head(10)[["feature", "in_model_A", "ks_stat", "smd", "day1_median", "day2_median"]].to_dict(orient="records"),
        "top_shap_pushing_attack_in_model_B": shap_b_df.head(10).to_dict(orient="records"),
        "execution_time_seconds": time.time() - start_time
    }
    
    findings_json_path = os.path.join(out_dir, "diagnostic_findings.json")
    with open(findings_json_path, "w") as f:
        json.dump(summary_dict, f, indent=2)
    print(f"\nSaved complete diagnostic findings: {findings_json_path}")
    
    print("\n" + "=" * 80)
    print(f"TASK 10 ANALYSIS COMPLETED IN {time.time() - start_time:.2f} SECONDS")
    print("=" * 80)

if __name__ == "__main__":
    main()
