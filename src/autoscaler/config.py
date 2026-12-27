"""Configuration dataclasses for Predictive Autoscaling (Stage 2: 50% Target + OPA)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple


ROOT_DIR = Path(__file__).resolve().parents[2]

FEATURES_6: Tuple[str, ...] = (
    "cpu_util_percent",
    "mem_util_percent",
    "net_in_bps",
    "net_out_bps",
    "disk_read_bytes_per_sec",
    "disk_write_bytes_per_sec",
)


@dataclass(frozen=True)
class PrometheusConfig:
    """Configuration for querying 15-minute observation windows from Prometheus."""

    namespace: str = "lstm-experiments"
    deployment_name: str = "workload-primary"
    container: str = "workload-engine"
    active_pod_metric: str = "workload_pod_active"
    pod_regex: Optional[str] = None
    interval_sec: int = 900
    scrape_interval_sec: int = 15
    seq_length: int = 10
    min_scrapes_per_bin: int = 50
    expected_scrapes_per_bin: int = 60
    allow_incomplete_pod_exclusion: bool = False
    prometheus_url: Optional[str] = None
    kubectl_prom_service: str = "project-system/services/prometheus:9090"
    request_timeout_sec: float = 10.0


@dataclass(frozen=True)
class PredictorConfig:
    """Configuration for loading the frozen Bitbrains-trained BiLSTM and scalers."""

    model_dir: Path = ROOT_DIR / "outputs" / "bitbrains_bilstm"
    expected_features: Tuple[str, ...] = FEATURES_6
    target_feature: str = "cpu_util_percent"
    seq_length: int = 10
    interval_sec: int = 900
    horizon_minutes: int = 15


@dataclass(frozen=True)
class ScalingPolicyConfig:
    """Target CPU (50%), hysteresis, cooldown, and cluster resource guardrails."""

    target_cpu_util_percent: float = 50.0
    min_replicas: int = 1
    max_replicas: int = 5
    scale_up_threshold_percent: float = 50.0
    scale_down_threshold_percent: float = 35.0
    cooldown_seconds: int = 900
    per_replica_cpu_request_cores: float = 0.8
    per_replica_mem_request_mib: float = 256.0
    node_allocatable_cpu_cores: float = 12.0
    node_allocatable_mem_mib: float = 6816.76
    max_cluster_cpu_utilization_fraction: float = 0.80
    max_cluster_mem_utilization_fraction: float = 0.80
    dry_run: bool = True

    def __post_init__(self) -> None:
        if not (0.0 < self.target_cpu_util_percent <= 100.0):
            raise ValueError("target_cpu_util_percent must be in (0, 100]")
        if self.min_replicas < 1:
            raise ValueError("min_replicas must be >= 1")
        if self.max_replicas < self.min_replicas:
            raise ValueError("max_replicas must be >= min_replicas")
        if self.scale_down_threshold_percent >= self.scale_up_threshold_percent:
            raise ValueError("scale_down_threshold_percent must be < scale_up_threshold_percent")
        if self.cooldown_seconds < 0:
            raise ValueError("cooldown_seconds must be >= 0")


@dataclass(frozen=True)
class OPAConfig:
    """Configuration for the independent OPA Rego Policy Validator."""

    opa_bin_path: Path = ROOT_DIR / "opa" / "bin" / "opa.exe"
    policy_path: Path = ROOT_DIR / "opa" / "policies" / "autoscaling.rego"
    rego_query: str = "data.autoscaler.policy.result"
    opa_server_url: Optional[str] = None
    timeout_sec: float = 5.0


@dataclass(frozen=True)
class KubernetesConfig:
    """Configuration for Kubernetes AppsV1 Deployment reading and scaling actuation."""

    kubectl_bin: str = "kubectl"
    request_timeout_sec: float = 15.0
    verify_attempts: int = 20
    verify_poll_interval_sec: float = 2.0


@dataclass(frozen=True)
class StandbyConfig:
    """Configuration for isolated Standby Pod pool lifecycle and traffic promotion."""

    kubectl_bin: str = "kubectl"
    namespace: str = "lstm-experiments"
    standby_deployment_name: str = "standby-workload-primary"
    standby_pool_label_key: str = "standby-pool"
    standby_pool_label_value: str = "standby-workload-primary"
    service_name: str = "workload-primary"
    traffic_label_key: str = "app"
    traffic_label_value: str = "workload-primary"
    state_label_key: str = "standby-state"
    warm_replicas: int = 1
    max_standby_replicas: int = 4
    readiness_attempts: int = 15
    readiness_poll_interval_sec: float = 2.0
    request_timeout_sec: float = 15.0


@dataclass(frozen=True)
class AutoscalerConfig:
    """Top-level configuration for the Predictive Autoscaler Pipeline."""

    prometheus: PrometheusConfig = field(default_factory=PrometheusConfig)
    predictor: PredictorConfig = field(default_factory=PredictorConfig)
    policy: ScalingPolicyConfig = field(default_factory=ScalingPolicyConfig)
    opa: OPAConfig = field(default_factory=OPAConfig)
    kubernetes: KubernetesConfig = field(default_factory=KubernetesConfig)
    standby: StandbyConfig = field(default_factory=StandbyConfig)
    decision_log_dir: Path = ROOT_DIR / "outputs" / "predictive_autoscaling"
