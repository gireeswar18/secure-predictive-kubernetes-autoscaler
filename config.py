"""
Configuration Module for CIC-DDoS2019 Dataset Inspection & Preparation.
Strictly focused on data engineering, memory monitoring, and representative sampling.
"""
from pathlib import Path
import os
import psutil

# Base project paths
PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_ROOT / "dataset"
DATASET_ORIGINAL = DATASET_DIR / "original"
DATASET_PROCESSED = DATASET_DIR / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
REPORTS_DIR = OUTPUTS_DIR / "reports"

# Ensure runtime output directories exist
for p in [DATASET_ORIGINAL, DATASET_PROCESSED, REPORTS_DIR]:
    p.mkdir(parents=True, exist_ok=True)

# Candidate search directories for recursive dataset discovery
DATASET_SEARCH_PATHS = [
    DATASET_ORIGINAL,
    PROJECT_ROOT / "CSV-01-12",
    PROJECT_ROOT
]

# Memory & Processing Configuration
CSV_CHUNK_SIZE = 25_000
MAX_RAM_WARNING_GB = 12.5
RANDOM_STATE = 42

# Target experimental dataset sizing
TARGET_TOTAL_RECORDS = 500_000

# Columns documented as potential data leakage or identifiers
POTENTIAL_LEAKAGE_AND_IDENTIFIERS = [
    "Unnamed: 0",          # Synthetic row index
    "Flow ID",             # Composite socket identifier with temporal string
    "Source IP",           # Testbed private IP (memorization vector)
    "Destination IP",      # Target server private IP (memorization vector)
    "Timestamp",           # Temporal testbed artifact
    "SimillarHTTP",        # Mixed payload text string artifact
    "Fwd Header Length.1"  # Exact duplicate of Fwd Header Length
]

def get_memory_status():
    """
    Monitors host RAM consumption using psutil.
    """
    mem = psutil.virtual_memory()
    used_gb = mem.used / (1024 ** 3)
    total_gb = mem.total / (1024 ** 3)
    available_gb = mem.available / (1024 ** 3)
    return {
        "used_gb": round(used_gb, 2),
        "total_gb": round(total_gb, 2),
        "available_gb": round(available_gb, 2),
        "percent": mem.percent
    }
