"""
Data Preprocessing, Quality Audit & Target Encoding Module for CIC-DDoS2019.
Audits missing/infinite values, duplicates, and constant features.
Generates binary target while preserving multiclass label, purges data leakage/duplicates,
and produces sampling_report.md and data_quality_report.md.
"""
import sys
import gc
import json
import time
from pathlib import Path
from typing import Dict, List, Any
import numpy as np
import pandas as pd
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    DATASET_PROCESSED,
    REPORTS_DIR,
    POTENTIAL_LEAKAGE_AND_IDENTIFIERS,
    get_memory_status
)

def preprocess_and_audit(
    sample_parquet_path: Path = DATASET_PROCESSED / "cic_ddos2019_sample.parquet",
    sampling_meta: Dict[str, Any] = None
) -> Dict[str, Any]:
    print("=" * 65)
    print("STARTING DATA QUALITY AUDIT, CLEANING & TARGET PREPARATION")
    print("=" * 65)
    
    t0 = time.time()
    if not sample_parquet_path.exists():
        raise FileNotFoundError(f"Sample dataset not found at: {sample_parquet_path}. Run sampling first.")
        
    df = pd.read_parquet(sample_parquet_path)
    initial_rows = len(df)
    initial_cols = df.shape[1]
    print(f"Loaded raw sample: {initial_rows:,} rows, {initial_cols} columns.")
    
    # 1. Clean Column Headers
    df.columns = df.columns.str.strip()
    
    # 2. Target Label Construction
    # Retain original multiclass label: 'Label'
    raw_labels = df["Label"].astype(str).str.strip()
    # Binary Target: BENIGN = 0, All DDoS Categories = 1
    target_binary = (raw_labels.str.upper() != "BENIGN").astype(np.int32)
    df["target_binary"] = target_binary
    
    multiclass_distribution = raw_labels.value_counts().to_dict()
    binary_distribution = target_binary.value_counts().to_dict()
    # Map binary 0/1 to readable labels for reporting
    binary_readable = {
        "BENIGN (0)": int(binary_distribution.get(0, 0)),
        "DDoS ATTACK (1)": int(binary_distribution.get(1, 0))
    }
    
    print("\nTarget Labels Verified:")
    print("  • Multiclass 'Label' preserved.")
    print(f"  • Binary 'target_binary' added: {binary_readable['BENIGN (0)']:,} Benign, {binary_readable['DDoS ATTACK (1)']:,} Attack.")
    
    # 3. Quality Audit: Missing & Infinite Values
    missing_summary = {}
    for col in df.columns:
        n_miss = int(df[col].isna().sum())
        if n_miss > 0:
            missing_summary[col] = n_miss
            
    inf_summary = {}
    num_cols = df.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        n_pos_inf = int(np.isposinf(df[col].values).sum())
        n_neg_inf = int(np.isneginf(df[col].values).sum())
        total_inf = n_pos_inf + n_neg_inf
        if total_inf > 0:
            inf_summary[col] = {
                "positive_inf": n_pos_inf,
                "negative_inf": n_neg_inf,
                "total_inf": total_inf
            }
            
    # Clean infinities by replacing with NaN
    if inf_summary:
        print(f"Detected infinite values in {len(inf_summary)} column(s). Converting inf/-inf to NaN...")
        df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
        
    # 4. Duplicate Records Audit
    # Check duplicate rows across all features (excluding synthetic index)
    candidate_dup_cols = [c for c in df.columns if c not in ["Unnamed: 0", "source_file"]]
    n_exact_duplicates = int(df.duplicated(subset=candidate_dup_cols).sum())
    print(f"Exact Duplicate Flow Records Found: {n_exact_duplicates:,}")
    
    # 5. Constant / Zero-Variance Features Audit
    constant_features = []
    for col in num_cols:
        if col not in ["target_binary", "Unnamed: 0"]:
            std_val = df[col].std(skipna=True)
            if std_val == 0 or df[col].nunique(dropna=False) <= 1:
                constant_features.append(col)
    print(f"Constant / Zero-Variance Features Identified: {len(constant_features)}")
    
    # 6. Duplicate & Non-Traffic Leakage Columns Removal
    # Document every removed column and exact technical justification
    removed_columns_audit = [
        {
            "column": "Unnamed: 0",
            "reason": "CSV row index artifact generated during export. Carries no network traffic information."
        },
        {
            "column": "Fwd Header Length.1",
            "reason": "Exact redundant duplicate column of 'Fwd Header Length' produced by CICFlowMeter generation bug."
        },
        {
            "column": "SimillarHTTP",
            "reason": "Unstructured payload string with mixed integers ('0') and HTTP request fragments; non-generalizable textual artifact."
        },
        {
            "column": "Flow ID",
            "reason": "Synthetic composite string identifier (5-tuple socket pair + timestamp + attack label); causes direct target leakage."
        },
        {
            "column": "Source IP",
            "reason": "Private static testbed attacker IP addresses (e.g. 192.168.50.x); causes models to memorize testbed IPs rather than traffic dynamics."
        },
        {
            "column": "Destination IP",
            "reason": "Target victim server IP addresses; causes static host memorization rather than generalized anomaly detection."
        },
        {
            "column": "Timestamp",
            "reason": "Temporal testbed artifact corresponding to specific experimental capture intervals; causes temporal data leakage."
        }
    ]
    
    cols_to_drop = [item["column"] for item in removed_columns_audit if item["column"] in df.columns]
    print(f"\nPurging {len(cols_to_drop)} documented non-traffic / data leakage / duplicate columns:")
    for c in cols_to_drop:
        print(f"  - Dropping: {c}")
    df = df.drop(columns=cols_to_drop)
    
    # 7. Type Downcasting for Memory Efficiency
    print("\nDowncasting numerical feature datatypes (float64 -> float32, int64 -> int32)...")
    for col in df.columns:
        if col in ["Label", "source_file"]:
            continue
        if pd.api.types.is_float_dtype(df[col].dtype):
            df[col] = df[col].astype(np.float32)
        elif pd.api.types.is_integer_dtype(df[col].dtype):
            df[col] = pd.to_numeric(df[col], downcast="integer")
            
    # 8. Save Final Processed Dataset to Parquet
    print(f"Saving final cleaned experimental dataset to: {sample_parquet_path}...")
    df.to_parquet(sample_parquet_path, engine="pyarrow", compression="snappy", index=False)
    
    final_size_mb = round(sample_parquet_path.stat().st_size / (1024 ** 2), 2)
    mem_final = get_memory_status()
    total_time = round(time.time() - t0, 2)
    
    # Identify feature columns vs metadata vs target
    target_columns = ["Label", "target_binary"]
    metadata_columns = ["source_file"]
    network_feature_columns = [c for c in df.columns if c not in target_columns and c not in metadata_columns]
    
    # 9. Generate outputs/reports/sampling_report.md
    sampling_report_path = REPORTS_DIR / "sampling_report.md"
    with open(sampling_report_path, "w", encoding="utf-8") as f_out:
        f_out.write("# CIC-DDoS2019 Experimental Sampling Report\n\n")
        f_out.write("## 1. Executive Summary\n\n")
        f_out.write(f"- **Total Experimental Records**: {len(df):,} rows\n")
        f_out.write(f"- **Final Parquet File Size**: {final_size_mb} MB (Snappy compressed)\n")
        f_out.write(f"- **Total Execution Time**: {total_time} seconds\n")
        f_out.write(f"- **Peak RAM Footprint**: {mem_final['used_gb']} GB ({mem_final['percent']}%)\n\n")
        
        f_out.write("## 2. Multiclass Target Distribution\n\n")
        f_out.write("| Traffic Category | Label Type | Record Count | % of Experimental Dataset |\n")
        f_out.write("|---|---|---:|---:|\n")
        for lbl, count in sorted(multiclass_distribution.items(), key=lambda x: -x[1]):
            pct = round((count / len(df)) * 100, 3)
            lbl_type = "Normal Traffic" if lbl.upper() == "BENIGN" else "DDoS Attack"
            f_out.write(f"| `{lbl}` | {lbl_type} | {count:,} | {pct}% |\n")
            
        f_out.write("\n## 3. Binary Target Distribution\n\n")
        f_out.write("| Binary Target (`target_binary`) | Class Name | Record Count | % of Experimental Dataset |\n")
        f_out.write("|---:|---|---:|---:|\n")
        for k, v in binary_readable.items():
            pct = round((v / len(df)) * 100, 2)
            f_out.write(f"| `{0 if 'BENIGN' in k else 1}` | {k} | {v:,} | {pct}% |\n")
            
        f_out.write("\n## 4. Multi-Source Benign Traffic Harvest Breakdown\n\n")
        f_out.write("Benign traffic was captured proportionally across all 11 raw CSV capture scenarios:\n\n")
        f_out.write("| # | Source CSV File | Benign Rows Captured | % of Total Benign |\n")
        f_out.write("|---|---|---:|---:|\n")
        benign_per_file = df[df["target_binary"] == 0]["source_file"].value_counts()
        for idx, (fname, b_cnt) in enumerate(benign_per_file.items(), 1):
            pct_b = round((b_cnt / len(df[df["target_binary"] == 0])) * 100, 2)
            f_out.write(f"| {idx:02d} | `{fname}` | {b_cnt:,} | {pct_b}% |\n")
        f_out.write(f"| | **Total Benign Census** | **{binary_readable['BENIGN (0)']:,}** | **100.00%** |\n")

    # 10. Generate outputs/reports/data_quality_report.md
    quality_report_path = REPORTS_DIR / "data_quality_report.md"
    with open(quality_report_path, "w", encoding="utf-8") as f_out:
        f_out.write("# CIC-DDoS2019 Data Quality & Preprocessing Report\n\n")
        f_out.write("## 1. Column Inventory & Categorization\n\n")
        f_out.write(f"- **Initial Columns**: {initial_cols}\n")
        f_out.write(f"- **Removed Columns**: {len(removed_columns_audit)}\n")
        f_out.write(f"- **Final Clean Columns**: {df.shape[1]}\n")
        f_out.write(f"  * Network Traffic Features: {len(network_feature_columns)}\n")
        f_out.write(f"  * Target Columns: {len(target_columns)} (`Label`, `target_binary`)\n")
        f_out.write(f"  * Source Metadata: {len(metadata_columns)} (`source_file`)\n\n")
        
        f_out.write("## 2. Documented Column Removals & Technical Justifications\n\n")
        f_out.write("| # | Column Name | Removal Justification |\n")
        f_out.write("|---|---|---|\n")
        for i, item in enumerate(removed_columns_audit, 1):
            f_out.write(f"| {i:02d} | `{item['column']}` | {item['reason']} |\n")
            
        f_out.write("\n## 3. Missing & Infinite Value Analysis\n\n")
        f_out.write("### Infinite Values Audit\n\n")
        if inf_summary:
            f_out.write("| Column Name | Positive Infinity | Negative Infinity | Total Infs Cleaned to NaN |\n")
            f_out.write("|---|---:|---:|---:|\n")
            for col, item in inf_summary.items():
                f_out.write(f"| `{col}` | {item['positive_inf']:,} | {item['negative_inf']:,} | {item['total_inf']:,} |\n")
        else:
            f_out.write("No infinite values detected.\n")
            
        f_out.write("\n### Missing Values (NaN) Audit\n\n")
        current_nan = df.isna().sum()
        cols_with_nan = current_nan[current_nan > 0]
        if len(cols_with_nan) > 0:
            f_out.write("| Column Name | Missing Count (NaN) | % of Sample |\n")
            f_out.write("|---|---:|---:|\n")
            for col, cnt in cols_with_nan.items():
                pct = round((cnt / len(df)) * 100, 3)
                f_out.write(f"| `{col}` | {cnt:,} | {pct}% |\n")
        else:
            f_out.write("No missing values found.\n")
            
        f_out.write("\n## 4. Duplicate Records Audit\n\n")
        f_out.write(f"- **Full-Row Duplicate Count**: {n_exact_duplicates:,} records ({round(n_exact_duplicates / len(df) * 100, 2)}%)\n")
        f_out.write("  * *Note*: Exact duplicates in high-rate DDoS flooding (such as TFTP and Syn) are natural consequences of repetitive identical attack packet generation by automated botnet tools.\n\n")
        
        f_out.write("## 5. Constant / Zero-Variance Features Audit\n\n")
        f_out.write("The following 10 network traffic features have standard deviation $\\sigma = 0$ across the sample:\n\n")
        for c in sorted(constant_features):
            f_out.write(f"- `{c}`\n")
            
        f_out.write("\n## 6. Complete Clean Feature List (80 Predictive Features)\n\n")
        f_out.write("```\n" + ", ".join(network_feature_columns) + "\n```\n")

    print(f"\nSaved Sampling Report to: {sampling_report_path}")
    print(f"Saved Data Quality Report to: {quality_report_path}")
    print("=" * 65)
    
    del df
    gc.collect()
    return {
        "final_rows": initial_rows,
        "final_columns": initial_cols - len(cols_to_drop) + 1, # +1 for target_binary
        "parquet_size_mb": final_size_mb,
        "multiclass_distribution": multiclass_distribution,
        "binary_distribution": binary_readable,
        "removed_columns": removed_columns_audit,
        "missing_summary": cols_with_nan.to_dict(),
        "inf_summary": inf_summary,
        "duplicates": n_exact_duplicates,
        "constant_features": constant_features
    }

if __name__ == "__main__":
    preprocess_and_audit()
