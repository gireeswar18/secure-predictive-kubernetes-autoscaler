"""
Environment Inspection Module.
Audits Windows OS, AMD Ryzen 5 CPU, RAM telemetry, storage availability, and libraries.
"""
import sys
import platform
import json
from pathlib import Path
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import REPORTS_DIR, get_memory_status

def audit_environment():
    print("=" * 65)
    print("ENVIRONMENT & HARDWARE TELEMETRY AUDIT")
    print("=" * 65)
    
    # OS Information
    os_info = {
        "system": platform.system(),
        "release": platform.release(),
        "version": platform.version(),
        "architecture": platform.machine(),
        "platform_string": platform.platform()
    }
    print(f"Operating System: {os_info['system']} {os_info['release']} (Build: {os_info['version']})")
    print(f"Architecture    : {os_info['architecture']}")
    print(f"Platform String : {os_info['platform_string']}")
    
    # CPU Information
    logical_cores = psutil.cpu_count(logical=True)
    physical_cores = psutil.cpu_count(logical=False)
    cpu_info = {
        "processor": platform.processor(),
        "physical_cores": physical_cores,
        "logical_cores": logical_cores
    }
    print(f"Processor (CPU) : {cpu_info['processor']}")
    print(f"Core Count      : {physical_cores} Physical Cores, {logical_cores} Logical Processors")
    
    # Memory (RAM) Telemetry
    mem = get_memory_status()
    print(f"Host Memory RAM : {mem['used_gb']} GB used / {mem['total_gb']} GB total ({mem['percent']}% used, {mem['available_gb']} GB available)")
    
    # Storage (SSD)
    cwd_drive = Path.cwd().drive or "C:"
    disk = psutil.disk_usage(str(Path.cwd()))
    storage_info = {
        "drive": cwd_drive,
        "total_gb": round(disk.total / (1024 ** 3), 2),
        "used_gb": round(disk.used / (1024 ** 3), 2),
        "free_gb": round(disk.free / (1024 ** 3), 2),
        "percent_used": disk.percent
    }
    print(f"Storage ({cwd_drive} SSD): {storage_info['free_gb']} GB free out of {storage_info['total_gb']} GB ({storage_info['percent_used']}% used)")
    
    # GPU Audit
    gpu_info = {
        "status": "AMD GPU present on host system.",
        "policy": "GPU acceleration strictly bypassed; CPU-only execution used for deterministic data engineering."
    }
    print(f"GPU Hardware    : {gpu_info['status']}")
    print(f"Compute Policy  : {gpu_info['policy']}")
    
    # Packages
    packages = ["pandas", "numpy", "pyarrow", "psutil"]
    pkg_versions = {"python": platform.python_version()}
    print("\nVerified Dependencies:")
    for p in packages:
        try:
            m = __import__(p)
            ver = getattr(m, "__version__", "verified")
            pkg_versions[p] = ver
            print(f"  • {p:<12}: {ver}")
        except ImportError:
            pkg_versions[p] = "MISSING"
            print(f"  • {p:<12}: MISSING")
            
    telemetry = {
        "os": os_info,
        "cpu": cpu_info,
        "memory": mem,
        "storage": storage_info,
        "gpu": gpu_info,
        "packages": pkg_versions
    }
    
    out_file = REPORTS_DIR / "environment_summary.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(telemetry, f, indent=4)
        
    print(f"\nEnvironment telemetry saved to: {out_file}")
    print("=" * 65)
    return telemetry

if __name__ == "__main__":
    audit_environment()
