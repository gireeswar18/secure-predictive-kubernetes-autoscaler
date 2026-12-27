# CIC-DDoS2019 Dataset Inspection & Experimental Dataset Preparation

**Objective:** Audit the raw CIC-DDoS2019 dataset (~21 GB), discover all attack categories, and prepare a representative experimental dataset (~500,000 records) without loading full files into RAM.

**Current Status:** Checkpoint 1 (Inspection & Sampling Proposal Submitted for User Approval).

---

## 1. Environment & Hardware Specifications

- **OS:** Windows 11 AMD64 (Build 10.0.26300)
- **CPU:** AMD Ryzen 5 (6 Cores / 12 Logical Processors)
- **RAM:** 16 GB Physical (Ceiling guardrail: 12.5 GB)
- **Storage:** NVMe SSD (Drive D:, 233 GB Free)
- **Python:** 3.14.6 AMD64

---

## 2. Directory Structure

```
Implementation/
│
├── .venv/                          # Isolated virtual environment
├── dataset/
│   ├── original/                   # Original dataset location (kept untouched)
│   └── processed/
│       └── cic_ddos2019_sample.parquet (Created upon approval)
│
├── src/
│   ├── environment_check.py        # System and hardware audit
│   ├── dataset_inspection.py       # Recursive discovery & line-counting
│   ├── sampling.py                 # Chunked representative sampling engine
│   └── preprocessing.py            # Quality audit, cleaning & binary target creation
│
├── outputs/
│   └── reports/
│       ├── environment_summary.json# System telemetry audit
│       ├── dataset_inventory.md    # Complete dataset structural inventory
│       ├── sampling_proposal.md    # Proposed class sampling quotas (~500k rows)
│       ├── sampling_report.md      # (Post-approval report)
│       └── data_quality_report.md  # (Post-approval report)
│
├── requirements.txt                # Locked data engineering packages
├── config.py                       # Global paths and memory limits
└── README.md                       # This document
```

---

## 3. PowerShell Commands

### Activate Environment
```powershell
.\.venv\Scripts\Activate.ps1
```

### Run Environment Check
```powershell
python src/environment_check.py
```

### Run Dataset Discovery & Inventory Audit
```powershell
python src/dataset_inspection.py
```

### Deactivate Environment
```powershell
deactivate
```
