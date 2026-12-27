"""
Reproducible Representative Sampling Module for CIC-DDoS2019.
Implements statistically justified chunk-stratified uniform random sampling without replacement.
Guarantees full capture timeline coverage, multi-source benign aggregation, and strict memory safety.
"""
import sys
import gc
import json
import time
import math
from pathlib import Path
from typing import Dict, List, Any
import numpy as np
import pandas as pd
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    DATASET_PROCESSED,
    CSV_CHUNK_SIZE,
    RANDOM_STATE,
    get_memory_status
)
from src.dataset_inspection import discover_csv_files, count_file_lines

# Approved Target Quotas
TARGET_ATTACK_QUOTA = 35_000

def sample_dataset(output_parquet_path: Path = DATASET_PROCESSED / "cic_ddos2019_sample.parquet") -> Dict[str, Any]:
    print("=" * 65)
    print("STARTING STATISTICALLY SOUND REPRESENTATIVE SAMPLING")
    print("=" * 65)
    
    t0 = time.time()
    files = discover_csv_files()
    if not files:
        raise FileNotFoundError("No raw CSV files discovered for sampling.")
        
    sampled_partitions = []
    class_tallies: Dict[str, int] = {}
    file_sample_breakdown = {}
    
    print("Approved Sampling Target Quotas:")
    print(f"  • Attack Quotas : {TARGET_ATTACK_QUOTA:,} per category (or 100% available for rare classes)")
    print("  • Benign Policy : 100% census across all 11 capture scenarios")
    print(f"  • Processing    : Chunk size = {CSV_CHUNK_SIZE:,} rows per iteration\n")
    
    for f_idx, fpath in enumerate(files, 1):
        file_t0 = time.time()
        fname = fpath.name
        
        # Determine total rows and chunks for this file
        total_file_rows = count_file_lines(fpath)
        total_chunks = max(1, math.ceil(total_file_rows / CSV_CHUNK_SIZE))
        
        # Calculate per-chunk quota for the attack class
        base_per_chunk = TARGET_ATTACK_QUOTA // total_chunks
        remainder = TARGET_ATTACK_QUOTA % total_chunks
        
        print(f"[{f_idx:02d}/{len(files):02d}] Streaming {fname:<20} ({total_file_rows:,} rows across {total_chunks:,} chunks)...")
        
        # Read header to determine exact columns
        header_df = pd.read_csv(fpath, nrows=2)
        header_df.columns = header_df.columns.str.strip()
        label_col = "Label" if "Label" in header_df.columns else header_df.columns[-1]
        
        # Stream chunks
        chunk_iter = pd.read_csv(fpath, chunksize=CSV_CHUNK_SIZE, low_memory=False)
        file_samples = []
        file_benign_count = 0
        file_attack_count = 0
        file_webddos_count = 0
        file_attack_label = None
        
        chunk_num = 0
        for chunk in chunk_iter:
            chunk_num += 1
            chunk.columns = chunk.columns.str.strip()
            
            # Attach source filename metadata
            chunk["source_file"] = fname
            
            # Extract labels
            chunk_labels = chunk[label_col].astype(str).str.strip()
            
            # 1. Harvest ALL Benign traffic in chunk
            benign_mask = (chunk_labels.str.upper() == "BENIGN")
            n_benign = int(benign_mask.sum())
            if n_benign > 0:
                benign_df = chunk[benign_mask].copy()
                file_samples.append(benign_df)
                file_benign_count += n_benign
                class_tallies["BENIGN"] = class_tallies.get("BENIGN", 0) + n_benign
                
            # 2. Harvest rare WebDDoS traffic in UDPLag.csv (100% collection)
            webddos_mask = (chunk_labels == "WebDDoS")
            n_web = int(webddos_mask.sum())
            if n_web > 0:
                web_df = chunk[webddos_mask].copy()
                file_samples.append(web_df)
                file_webddos_count += n_web
                class_tallies["WebDDoS"] = class_tallies.get("WebDDoS", 0) + n_web
                
            # 3. Chunk-Stratified Uniform Sampling for Primary Attack Class
            attack_mask = (~benign_mask) & (~webddos_mask)
            chunk_attack_df = chunk[attack_mask]
            n_available_attack = len(chunk_attack_df)
            
            if n_available_attack > 0:
                if file_attack_label is None:
                    file_attack_label = chunk_attack_df[label_col].iloc[0]
                    
                target_chunk_quota = base_per_chunk + (1 if chunk_num <= remainder else 0)
                n_take = min(target_chunk_quota, n_available_attack)
                
                if n_take > 0:
                    sampled_attack = chunk_attack_df.sample(
                        n=n_take,
                        replace=False,
                        random_state=RANDOM_STATE + chunk_num
                    )
                    file_samples.append(sampled_attack)
                    file_attack_count += n_take
                    
            if chunk_num % 100 == 0:
                mem = get_memory_status()
                print(f"    Chunk {chunk_num:>3d}/{total_chunks}: Sampled {file_attack_count:>5,} attacks, {file_benign_count:>5,} benign | RAM: {mem['used_gb']} GB")

        # Update tallies for this file's attack label
        if file_attack_label:
            class_tallies[file_attack_label] = class_tallies.get(file_attack_label, 0) + file_attack_count
            
        if file_samples:
            file_consolidated = pd.concat(file_samples, ignore_index=True)
            sampled_partitions.append(file_consolidated)
            del file_samples
            
        file_duration = round(time.time() - file_t0, 2)
        file_total_sampled = file_benign_count + file_attack_count + file_webddos_count
        file_sample_breakdown[fname] = {
            "attack_label": file_attack_label,
            "attack_sampled": file_attack_count,
            "benign_sampled": file_benign_count,
            "webddos_sampled": file_webddos_count,
            "total_sampled": file_total_sampled,
            "duration_sec": file_duration
        }
        print(f"  Finished {fname}: {file_total_sampled:>7,} sampled ({file_attack_count:,} {file_attack_label}, {file_benign_count:,} Benign) in {file_duration}s")
        gc.collect()

    print("\nConsolidating all sampled partitions across files...")
    df_final = pd.concat(sampled_partitions, ignore_index=True)
    del sampled_partitions
    gc.collect()
    
    # Shuffle full dataset with seed 42 to break file-sequential ordering
    print("Applying global deterministic shuffle (random_state=42)...")
    df_final = df_final.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)
    
    # Persist intermediate raw sample as Parquet
    print(f"Writing experimental sample to Parquet: {output_parquet_path}...")
    for c in df_final.select_dtypes(include=["object"]).columns:
        df_final[c] = df_final[c].astype(str)
        
    df_final.to_parquet(output_parquet_path, engine="pyarrow", compression="snappy", index=False)
    
    total_time = round(time.time() - t0, 2)
    parquet_size_mb = round(output_parquet_path.stat().st_size / (1024 ** 2), 2)
    mem_final = get_memory_status()
    
    print("\n" + "=" * 65)
    print("REPRESENTATIVE SAMPLING COMPLETED")
    print("=" * 65)
    print(f"Total Records Harvested : {len(df_final):,} rows")
    print(f"Total Column Attributes : {df_final.shape[1]} columns")
    print(f"Parquet File Size on SSD: {parquet_size_mb} MB")
    print(f"Total Processing Time   : {total_time} seconds")
    print(f"Host RAM at Completion  : {mem_final['used_gb']} GB ({mem_final['percent']}%)")
    
    print("\nFinal Harvested Class Distribution:")
    for lbl, count in sorted(class_tallies.items(), key=lambda x: -x[1]):
        pct = (count / len(df_final)) * 100
        print(f"  • {lbl:<15}: {count:>8,} records ({pct:>5.2f}%)")
        
    summary_metadata = {
        "output_path": str(output_parquet_path),
        "total_records": len(df_final),
        "total_columns": df_final.shape[1],
        "file_size_mb": parquet_size_mb,
        "class_distribution": class_tallies,
        "file_breakdown": file_sample_breakdown,
        "processing_time_sec": total_time,
        "memory_telemetry": mem_final
    }
    
    del df_final
    gc.collect()
    return summary_metadata

if __name__ == "__main__":
    sample_dataset()
