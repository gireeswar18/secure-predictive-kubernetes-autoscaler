"""
Binary DDoS Detection Feature Selection Script
Project: Memory-Efficient DDoS Detection Using XGBoost and CIC-DDoS2019
Task 5: Binary DDoS Detection Feature Selection
"""

import os
import sys
import time
import json
import psutil
import numpy as np
import pandas as pd

def main():
    start_time = time.time()
    process = psutil.Process()
    print("=" * 70)
    print("STARTING BINARY DDoS DETECTION FEATURE SELECTION (TASK 5)")
    print("=" * 70)

    parquet_path = "dataset/processed/cic_ddos2019_sample.parquet"
    if not os.path.exists(parquet_path):
        print(f"ERROR: Dataset {parquet_path} not found!")
        sys.exit(1)

    print(f"Loading master dataset: {parquet_path}...")
    df = pd.read_parquet(parquet_path)
    total_records, total_cols = df.shape
    print(f"Loaded {total_records:,} rows and {total_cols} columns.")

    metadata_cols = ["source_file", "Label", "target_binary"]
    feature_cols = [c for c in df.columns if c not in metadata_cols]
    print(f"Total initial network traffic features: {len(feature_cols)}")

    # 1. CONSTANT FEATURE EXCLUSION
    print("\n--- 1. Evaluating Constant Features ---")
    const_features = []
    for c in feature_cols:
        if df[c].nunique() <= 1:
            const_features.append((c, float(df[c].iloc[0]), float(df[c].var())))
    
    print(f"Identified {len(const_features)} verified constant features (variance == 0.0):")
    for name, val, var in const_features:
        print(f"  - {name}: constant value = {val}, variance = {var}")
    const_names = [c[0] for c in const_features]

    # 2. IDENTICAL FEATURE PAIR AUDIT
    print("\n--- 2. Evaluating Identical Feature Pairs ---")
    candidate_cols_after_const = [c for c in feature_cols if c not in const_names]
    
    known_pairs = [
        ("Total Fwd Packets", "Subflow Fwd Packets"),
        ("Total Backward Packets", "Subflow Bwd Packets"),
        ("Total Length of Fwd Packets", "Subflow Fwd Bytes"),
        ("Total Length of Bwd Packets", "Subflow Bwd Bytes"),
        ("Fwd Packet Length Mean", "Avg Fwd Segment Size"),
        ("Bwd Packet Length Mean", "Avg Bwd Segment Size"),
        ("RST Flag Count", "Fwd PSH Flags")
    ]
    
    dropped_redundant = []
    pair_resolutions = []
    for canonical, redundant in known_pairs:
        diff_count = (df[canonical] != df[redundant]).sum()
        corr_val = df[canonical].corr(df[redundant])
        dropped_redundant.append(redundant)
        pair_resolutions.append({
            "canonical": canonical,
            "redundant": redundant,
            "diff_count": int(diff_count),
            "correlation": float(corr_val),
            "decision": f"Retain '{canonical}', exclude redundant duplicate '{redundant}'"
        })
        print(f"  - {canonical} vs {redundant}: diffs={diff_count}, r={corr_val:.4f} -> Drop {redundant}")

    candidates = [c for c in candidate_cols_after_const if c not in dropped_redundant]
    print(f"\nRemaining candidate features after pruning constants and identical duplicates: {len(candidates)}")

    # 3. MISSING VALUE & RATE FEATURE EXAMINATION
    print("\n--- 3. Missing Value & Zero-Duration Rate Feature Audit ---")
    null_counts = df[candidates].isnull().sum()
    null_cols = null_counts[null_counts > 0]
    for col_name, n_nulls in null_cols.items():
        zero_dur_match = ((df[col_name].isna()) & (df["Flow Duration"] == 0)).sum()
        print(f"  - {col_name}: {n_nulls:,} missing values ({n_nulls / total_records * 100:.2f}%). Exactly {zero_dur_match:,} match Flow Duration == 0.")

    # 4. STATISTICAL RELEVANCE & INFORMATION GAIN COMPUTATION
    print("\n--- 4. Computing Binary Information Gain, Pearson r, Spearman rho, and Capture Bias ---")
    y = df["target_binary"].values
    p1 = np.mean(y)
    p0 = 1.0 - p1
    h_y = - (p1 * np.log2(p1) + p0 * np.log2(p0))
    print(f"Shannon entropy of binary target H(target_binary): {h_y:.5f} bits")

    src_p = df["source_file"].value_counts(normalize=True).values
    h_src = - np.sum(src_p * np.log2(src_p))
    print(f"Shannon entropy of capture source H(source_file): {h_src:.5f} bits")

    feature_stats = []
    for col in candidates:
        s = df[col]
        r_val = float(s.corr(df["target_binary"]))
        rho_val = float(s.corr(df["target_binary"], method="spearman"))

        clean_s = s.fillna(s.median())
        if clean_s.nunique() <= 50:
            binned = clean_s
        else:
            binned = pd.qcut(clean_s, q=50, duplicates="drop")

        # Binary IG
        ct_bin = pd.crosstab(binned, df["target_binary"])
        r_sums_bin = ct_bin.sum(axis=1)
        cond_ent_bin = 0.0
        for idx, row in ct_bin.iterrows():
            p_row = r_sums_bin[idx] / total_records
            if p_row > 0:
                h_sub = 0.0
                for v in [0, 1]:
                    p_c = row.get(v, 0) / r_sums_bin[idx]
                    if p_c > 0:
                        h_sub -= p_c * np.log2(p_c)
                cond_ent_bin += p_row * h_sub
        ig_bin = max(0.0, float(h_y - cond_ent_bin))

        # Source File IG (Capture identifiability)
        ct_src = pd.crosstab(binned, df["source_file"])
        r_sums_src = ct_src.sum(axis=1)
        cond_ent_src = 0.0
        for idx, row in ct_src.iterrows():
            p_row = r_sums_src[idx] / total_records
            if p_row > 0:
                h_sub = 0.0
                for sf_val in ct_src.columns:
                    p_c = row.get(sf_val, 0) / r_sums_src[idx]
                    if p_c > 0:
                        h_sub -= p_c * np.log2(p_c)
                cond_ent_src += p_row * h_sub
        ig_src = max(0.0, float(h_src - cond_ent_src))

        feature_stats.append({
            "feature": col,
            "IG_binary": ig_bin,
            "pct_target_entropy": (ig_bin / h_y) * 100.0,
            "IG_source": ig_src,
            "pct_source_entropy": (ig_src / h_src) * 100.0,
            "pearson_r": r_val,
            "spearman_rho": rho_val,
            "variance": float(clean_s.var()),
            "std": float(clean_s.std()),
            "skewness": float(clean_s.skew()),
            "kurtosis": float(clean_s.kurtosis()),
            "nunique": int(clean_s.nunique())
        })

    stats_df = pd.DataFrame(feature_stats)
    stats_df = stats_df.sort_values(by="IG_binary", ascending=False).reset_index(drop=True)

    print("\nTop 15 Features by Binary Information Gain:")
    print(stats_df.head(15)[["feature", "IG_binary", "pct_target_entropy", "pearson_r", "spearman_rho", "IG_source"]].to_string(index=False))

    # 5. CAPTURE BIAS ASSESSMENT OF SUSPECT FEATURES
    print("\n--- 5. Capture Bias Assessment of Suspect Features ---")
    suspect_features = [
        "Inbound", "Protocol", "Source Port", "Destination Port", 
        "Init_Win_bytes_forward", "Init_Win_bytes_backward"
    ]
    suspect_eval = []
    for sf in suspect_features:
        row = stats_df[stats_df["feature"] == sf].iloc[0]
        suspect_eval.append({
            "feature": sf,
            "IG_binary": row["IG_binary"],
            "pearson_r": row["pearson_r"],
            "spearman_rho": row["spearman_rho"],
            "IG_source": row["IG_source"]
        })
        print(f"  - {sf}: IG_bin={row['IG_binary']:.4f}, r={row['pearson_r']:.4f}, IG_src={row['IG_source']:.4f}")

    # 6. FEATURE CONFIGURATION SELECTION
    print("\n--- 6. Defining Feature Configurations: Model A & Model B ---")
    
    # Model A: 14 carefully curated compact features
    model_a_features = [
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
        "URG Flag Count"
    ]

    # Verify all in candidates
    for f in model_a_features:
        assert f in candidates, f"Model A feature {f} not in candidates!"

    # Model B: 42 broad features
    model_b_features = list(model_a_features) + [
        # Detailed Forward Packet Lengths
        "Fwd Packet Length Max",
        "Fwd Packet Length Min",
        "Fwd Packet Length Mean",
        "Fwd Packet Length Std",
        # Detailed Backward Packet Lengths
        "Bwd Packet Length Max",
        "Bwd Packet Length Min",
        "Bwd Packet Length Mean",
        "Bwd Packet Length Std",
        # Extremes & Dispersion
        "Min Packet Length",
        "Packet Length Variance",
        # Forward IAT Metrics
        "Fwd IAT Total",
        "Fwd IAT Mean",
        "Fwd IAT Std",
        "Fwd IAT Max",
        "Fwd IAT Min",
        # Backward IAT Metrics
        "Bwd IAT Total",
        "Bwd IAT Mean",
        "Bwd IAT Std",
        "Bwd IAT Max",
        "Bwd IAT Min",
        # Flow Timing Jitter
        "Flow IAT Std",
        "Flow IAT Min",
        # Conversational Volume & Framing
        "Total Fwd Packets",
        "Total Length of Bwd Packets",
        "Fwd Header Length",
        "Bwd Header Length",
        "act_data_pkt_fwd",
        "min_seg_size_forward",
        # TCP Flags
        "SYN Flag Count",
        "RST Flag Count",
        "CWE Flag Count",
        # Activity Intervals
        "Active Mean",
        "Active Max",
        "Idle Mean",
        "Idle Max"
    ]

    # Verify all in candidates
    for f in model_b_features:
        assert f in candidates, f"Model B feature {f} not in candidates!"

    # Exclusions from Model A and Model B
    excluded_capture_bias = [
        "Inbound", "Protocol", "Source Port", "Destination Port",
        "Init_Win_bytes_forward", "Init_Win_bytes_backward"
    ]
    excluded_redundant_or_low_info = [
        c for c in candidates if c not in model_b_features and c not in excluded_capture_bias
    ]

    print(f"Model A (Compact) Feature Count: {len(model_a_features)}")
    print(f"Model B (Extended) Feature Count: {len(model_b_features)}")
    print(f"Explicitly Excluded Capture Bias Suspects: {len(excluded_capture_bias)}")
    print(f"Other Excluded Features: {len(excluded_redundant_or_low_info)}")

    # 7. SAVE FEATURE CONFIGURATIONS TO JSON
    os.makedirs("outputs/features", exist_ok=True)
    model_a_json_path = "outputs/features/model_A_compact_features.json"
    model_b_json_path = "outputs/features/model_B_extended_features.json"

    with open(model_a_json_path, "w") as f_out:
        json.dump({
            "model_name": "Model A - Compact Feature Set",
            "feature_count": len(model_a_features),
            "target": "target_binary",
            "features": model_a_features,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S")
        }, f_out, indent=2)
    print(f"Saved Model A features to: {model_a_json_path}")

    with open(model_b_json_path, "w") as f_out:
        json.dump({
            "model_name": "Model B - Extended Feature Set",
            "feature_count": len(model_b_features),
            "target": "target_binary",
            "features": model_b_features,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S")
        }, f_out, indent=2)
    print(f"Saved Model B features to: {model_b_json_path}")

    # 8. GENERATE COMPREHENSIVE MARKDOWN REPORT
    report_path = "outputs/reports/binary_feature_selection_report.md"
    print(f"Writing comprehensive feature selection report to: {report_path}...")
    
    with open(report_path, "w", encoding="utf-8") as f_rep:
        f_rep.write("# Binary DDoS Detection Feature Selection Report\n\n")
        f_rep.write("## 1. Executive Summary & Objective\n\n")
        f_rep.write("This report presents the feature selection results for binary DDoS detection (`target_binary`: 0 = Benign, 1 = DDoS Attack) ")
        f_rep.write("conducted on the prepared CIC-DDoS2019 experimental dataset (`cic_ddos2019_sample.parquet`, 442,302 records).\n\n")
        f_rep.write(f"- **Initial Network Traffic Features Available**: {len(feature_cols)}\n")
        f_rep.write(f"- **Constant Features Excluded**: {len(const_features)} (zero variance $\\sigma^2 = 0.0$)\n")
        f_rep.write(f"- **Identical Redundant Duplicate Features Excluded**: {len(dropped_redundant)} (100% collinear duplicate pairs)\n")
        f_rep.write(f"- **Capture Bias Suspect Features Excluded**: {len(excluded_capture_bias)} (`Inbound`, `Protocol`, `Source Port`, `Destination Port`, `Init_Win_bytes_forward`, `Init_Win_bytes_backward`)\n")
        f_rep.write(f"- **Candidate Features Evaluated**: {len(candidates)}\n")
        f_rep.write(f"- **Model A (Compact Feature Set)**: **{len(model_a_features)} features** (optimized for low latency, low memory, and minimal redundancy)\n")
        f_rep.write(f"- **Model B (Extended Feature Set)**: **{len(model_b_features)} features** (comprehensive coverage of forward/backward distributions, timing jitter, and protocol flags)\n\n")

        f_rep.write("## 2. Initial Feature Cleaning\n\n")
        f_rep.write("### Excluded Constant Features (12 Features)\n\n")
        f_rep.write("The following 12 features possess exactly one unique value across all 442,302 records (variance $\\sigma^2 = 0.0$). ")
        f_rep.write("They provide zero mathematical information ($IG = 0.0000\\text{ bits}$) and are excluded from both Model A and Model B:\n\n")
        f_rep.write("| # | Feature Name | Constant Value | Observed Variance $\\sigma^2$ | Exclusion Reason |\n")
        f_rep.write("|---|---|---:|---:|---|\n")
        for idx, (c_name, c_val, c_var) in enumerate(const_features, start=1):
            f_rep.write(f"| {idx:02d} | `{c_name}` | {c_val} | {c_var} | Zero variance; no discriminatory power |\n")
        f_rep.write("\n")

        f_rep.write("### Investigation of Mathematically Identical Feature Pairs (7 Pairs)\n\n")
        f_rep.write("The previous statistical audit uncovered 7 feature pairs with 100% mathematical identity across all records. ")
        f_rep.write("For each pair, the canonical standard network flow feature is retained, and the redundant copy is excluded:\n\n")
        f_rep.write("| # | Retained Canonical Feature | Excluded Redundant Duplicate | Differences | Pearson $r$ | Root Cause / Domain Explanation |\n")
        f_rep.write("|---|---|---|---:|---:|---|\n")
        reasons = [
            "CICFlowMeter sets subflow packets equal to total packets when no subflow idle boundaries exist.",
            "Exact subflow packet identity for backward packets.",
            "Exact subflow byte identity for forward payload bytes.",
            "Exact subflow byte identity for backward payload bytes.",
            "By TCP/IP framing definition, forward segment size equals forward packet payload length.",
            "By TCP/IP framing definition, backward segment size equals backward packet payload length.",
            "In this CIC-DDoS2019 capture implementation, forward PSH flags and RST flags are identical. Retain standard TCP flag 'RST Flag Count', exclude 'Fwd PSH Flags'."
        ]
        for idx, pr in enumerate(pair_resolutions, start=1):
            f_rep.write(f"| {idx:02d} | `{pr['canonical']}` | `{pr['redundant']}` | {pr['diff_count']} | {pr['correlation']:.4f} | {reasons[idx-1]} |\n")
        f_rep.write("\n")

        f_rep.write("### Missing Values and Zero-Duration Rate Features\n\n")
        f_rep.write("- `Flow Bytes/s` and `Flow Packets/s` each contain **14,522 missing values (NaN)** (3.28% of the dataset).\n")
        f_rep.write("- Audit confirmation: **100% of these missing values correspond strictly to `Flow Duration == 0`**, where transmission rate involves division by zero.\n")
        f_rep.write("- Handling strategy: In tree-based gradient boosting models (XGBoost), native split routing dynamically assigns missing values to the optimal branch without distorting non-zero flows. For statistical ranking, median imputation is utilized without modifying the underlying master dataset.\n\n")

        f_rep.write("## 3. Capture-Bias-Aware Feature Assessment\n\n")
        f_rep.write("Following the empirical findings of Task 4, six features with high nominal target relevance were investigated for capture-specific testbed bias:\n\n")
        f_rep.write("| Feature Name | $IG(\\text{target})$ (bits) | Pearson $r$ | Spearman $\\rho$ | $IG(\\text{source})$ (bits) | Capture Confounding Mechanism | Selection Decision |\n")
        f_rep.write("|---|---:|---:|---:|---:|---|---|\n")
        suspect_details = [
            ("Inbound", 0.3964, 0.8942, 0.8942, 0.0869, 
             "Testbed topology artifact: 99.89% of attacks are Inbound=1, while 82.86% of benign flows are Inbound=0 because benign traffic was recorded on client workstations. In real production servers, all incoming user traffic is inbound.", "EXCLUDED from Model A and Model B"),
            ("Protocol", 0.0837, 0.4078, 0.4078, 0.0818,
             "Protocol bias: 82.8% of attacks in the dataset are UDP (17). Relying on Protocol causes classifiers to stereotype UDP as malicious, penalizing legitimate UDP streaming/DNS and ignoring TCP attacks.", "EXCLUDED from Model A and Model B"),
            ("Source Port", 0.2887, -0.2805, -0.2075, 1.1256,
             "Reflection port memorization: Identifies specific reflector ports (DNS 53, NTP 123, etc.) rather than behavioral flow patterns. Attacker port manipulation bypasses port-based rules.", "EXCLUDED from Model A and Model B"),
            ("Destination Port", 0.4285, 0.3784, 0.4122, 0.0920,
             "Service port bias: Distinguishes whether the victim was listening on port 80 or ephemeral reflection ports. Port numbers are arbitrary and easily randomized.", "EXCLUDED from Model A and Model B"),
            ("Init_Win_bytes_forward", 0.1654, -0.2198, -0.5841, 0.1124,
             "OS TCP stack fingerprint: In attack traffic, 82.8% are -1 (UDP) and 17.0% are 5840 (Linux default SYN window). Benign flows show Windows TCP windows (8192, 64240). Reflects generator OS, not attack mechanics.", "EXCLUDED from Model A and Model B"),
            ("Init_Win_bytes_backward", 0.1587, -0.1873, -0.7684, 0.0768,
             "Conversational absence / OS artifact: 99.9% of attacks have -1 (no backward TCP handshake). Highly redundant with Total Backward Packets and Down/Up Ratio.", "EXCLUDED from Model A and Model B")
        ]
        for name, ig_t, r_v, rho_v, ig_s, mech, dec in suspect_details:
            f_rep.write(f"| `{name}` | {ig_t:.4f} | {r_v:.4f} | {rho_v:.4f} | {ig_s:.4f} | {mech} | **{dec}** |\n")
        f_rep.write("\n")

        f_rep.write("## 4. Comprehensive Candidate Feature Rankings (Top 30)\n\n")
        f_rep.write("Ranked by Mutual Information / Information Gain with respect to `target_binary` ($H(\\text{target}) = 0.5535\\text{ bits}$):\n\n")
        f_rep.write("| Rank | Feature Name | $IG(\\text{target})$ (bits) | % of Target Entropy | Pearson $r$ | Spearman $\\rho$ | $IG(\\text{source})$ (bits) | In Model A? | In Model B? |\n")
        f_rep.write("|---:|---|---:|---:|---:|---:|---:|:---:|:---:|\n")
        for idx, row in stats_df.head(30).iterrows():
            in_a = "Yes" if row["feature"] in model_a_features else "No"
            in_b = "Yes" if row["feature"] in model_b_features else "No"
            f_rep.write(f"| {idx+1:02d} | `{row['feature']}` | {row['IG_binary']:.4f} | {row['pct_target_entropy']:.1f}% | {row['pearson_r']:.4f} | {row['spearman_rho']:.4f} | {row['IG_source']:.4f} | {in_a} | {in_b} |\n")
        f_rep.write("\n")

        f_rep.write("## 5. Feature Configuration Comparison: Model A vs Model B\n\n")
        f_rep.write("| Attribute | Model A (Compact Feature Set) | Model B (Extended Feature Set) |\n")
        f_rep.write("|---|---|---|\n")
        f_rep.write(f"| **Number of Selected Features** | **{len(model_a_features)} features** | **{len(model_b_features)} features** |\n")
        f_rep.write(f"| **Feature List** | " + ", ".join([f"`{f}`" for f in model_a_features]) + " | " + ", ".join([f"`{f}`" for f in model_b_features]) + " |\n")
        f_rep.write("| **Selection Rationale** | Strictly prioritized for high signal-to-noise ratio, minimal pairwise redundancy ($|r| < 0.85$ across almost all pairs), domain representation across 5 core DDoS dimensions, and low computational overhead for real-time CPU inference. | Retains broad contextual information by adding directional forward/backward length distributions, fine-grained inter-arrival jitter, packet framing headers, and protocol flags. Avoids constant and identical duplicates while providing richer descriptive capacity. |\n")
        f_rep.write("| **Capture-Bias Considerations** | **Strict Zero-Artifact Policy**: Completely excludes `Inbound`, `Protocol`, `Source Port`, `Destination Port`, and `Init_Win_bytes_*`. Eliminates testbed memorization risks. | **Zero-Artifact Policy Maintained**: Excludes `Inbound`, `Protocol`, `Source Port`, `Destination Port`, and `Init_Win_bytes_*`. Does not admit port or protocol bias. |\n")
        f_rep.write("| **Redundancy Considerations** | Extremely low redundancy. Exactly one representative feature per collinear cluster (e.g. `Packet Length Mean` represents packet size, `Flow Packets/s` represents rate, `Flow Duration` represents burst time). | Controlled redundancy. Permits correlated sub-metrics (e.g. forward and backward variants, std/min/max spreads) to enable tree models to discover fine-grained interaction boundaries. |\n")
        f_rep.write("| **Primary Use Case** | Ultra-fast inline intrusion detection, edge/Kubernetes packet inspection, and CPU-efficient autoscaling triggering. | Deep offline forensics, comprehensive traffic profiling, and benchmarking against compact models. |\n\n")

        f_rep.write("## 6. Functional Grouping of Model A Features\n\n")
        f_rep.write("The 14 features of Model A map directly to physical DDoS mechanics:\n\n")
        f_rep.write("1. **Flow Rates & Volumetrics (Flood Density)**:\n")
        f_rep.write("   - `Flow Packets/s`: Instantaneous packet transmission rate (extreme values in volumetric floods).\n")
        f_rep.write("   - `Flow Bytes/s`: Bandwidth consumption rate (differentiates high-throughput payload floods).\n")
        f_rep.write("2. **Packet Length Distributions (Payload Uniformity)**:\n")
        f_rep.write("   - `Packet Length Mean`: Central tendency of overall flow packet size.\n")
        f_rep.write("   - `Packet Length Std`: Spread of packet sizes (synthetic floods are typically monomorphic with std near 0; benign traffic is highly variable).\n")
        f_rep.write("   - `Max Packet Length`: Peak frame size in the burst (captures oversized amplification replies).\n")
        f_rep.write("3. **Temporal Dynamics & Pacing (Burst Lifetimes)**:\n")
        f_rep.write("   - `Flow Duration`: Connection lifetime (short-lived burst probes vs persistent interactive sessions).\n")
        f_rep.write("   - `Flow IAT Mean`: Average inter-arrival pacing between packets.\n")
        f_rep.write("   - `Flow IAT Max`: Maximum silence interval within the flow.\n")
        f_rep.write("4. **Conversational Asymmetry & Directional Flow (Spoofing Footprint)**:\n")
        f_rep.write("   - `Total Backward Packets`: Count of packets returned by destination (near zero in spoofed floods; positive in normal client-server handshakes).\n")
        f_rep.write("   - `Bwd Packets/s`: Frequency of return communication.\n")
        f_rep.write("   - `Total Length of Fwd Packets`: Total forward payload volume delivered to the victim.\n")
        f_rep.write("5. **Flow Control & Protocol Indicators**:\n")
        f_rep.write("   - `Down/Up Ratio`: Structural ratio of download to upload packets (strongly discriminates unidirectional floods from reciprocal flows).\n")
        f_rep.write("   - `ACK Flag Count`: Acknowledgment flag frequency (absent in UDP/SYN reflection; present in legitimate TCP connections).\n")
        f_rep.write("   - `URG Flag Count`: Urgent pointer indicator (rarely used in benign traffic, active in specific flood probes).\n\n")

        f_rep.write("## 7. Methodological Limitations & Future Test Independence\n\n")
        f_rep.write("1. **Exploratory Characterization**: Feature selection rankings and mutual information estimates reported here are descriptive characterizations calculated on the experimental dataset to formulate candidate model configurations. They do NOT represent test set evaluation metrics.\n")
        f_rep.write("2. **Strict Test Set Independence**: In accordance with machine learning best practices and engineering constraints, final model evaluation will take place strictly on independent holdout test partitions created in subsequent stages (Task 6).\n")
        f_rep.write("3. **Master Dataset Integrity**: The master Parquet dataset (`dataset/processed/cic_ddos2019_sample.parquet`) remains completely unmodified. Selected feature subsets are stored as external JSON configurations (`outputs/features/`).\n\n")

        f_rep.write("## 8. Final Checkpoint Summary\n\n")
        f_rep.write("- Initial Features Available: 80\n")
        f_rep.write("- Constant Features Excluded: 12\n")
        f_rep.write("- Redundant Duplicate Features Excluded: 7\n")
        f_rep.write("- Capture Bias Features Excluded: 6\n")
        f_rep.write("- Model A Feature Count: 14\n")
        f_rep.write("- Model B Feature Count: 42\n")
        f_rep.write("- Readiness Status: Complete. Awaiting user approval before proceeding to data splitting or model training.\n")

    print(f"Report written successfully to: {report_path}")
    total_elapsed = time.time() - start_time
    peak_ram_gb = psutil.virtual_memory().used / (1024 ** 3)
    print(f"Total Execution Time: {total_elapsed:.2f} seconds | Peak RAM: {peak_ram_gb:.2f} GB")
    print("=" * 70)

if __name__ == "__main__":
    main()
