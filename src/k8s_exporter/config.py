"""Configuration for the custom Kubernetes metrics exporter."""

from dataclasses import dataclass, field
import os
from typing import Optional, Set


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_csv_set(name: str, default: Set[str]) -> Set[str]:
    raw = os.getenv(name)
    if raw is None:
        return set(default)
    return {item.strip() for item in raw.split(",") if item.strip()}


@dataclass
class ExporterConfig:
    """Runtime settings for kubelet/API polling and Prometheus /metrics exposition."""

    listen_host: str = field(default_factory=lambda: os.getenv("EXPORTER_HOST", "0.0.0.0"))
    listen_port: int = field(default_factory=lambda: int(os.getenv("EXPORTER_PORT", "9100")))
    poll_interval_sec: float = field(default_factory=lambda: float(os.getenv("POLL_INTERVAL_SECONDS", "15")))
    min_delta_sec: float = field(default_factory=lambda: float(os.getenv("MIN_DELTA_SECONDS", "5.0")))
    request_timeout_sec: float = field(default_factory=lambda: float(os.getenv("K8S_REQUEST_TIMEOUT_SECONDS", "5.0")))

    api_server_url: str = field(
        default_factory=lambda: os.getenv("KUBERNETES_API_URL", "https://kubernetes.default.svc")
    )
    service_account_token_path: str = field(
        default_factory=lambda: os.getenv(
            "K8S_TOKEN_PATH", "/var/run/secrets/kubernetes.io/serviceaccount/token"
        )
    )
    ca_cert_path: str = field(
        default_factory=lambda: os.getenv(
            "K8S_CA_CERT_PATH", "/var/run/secrets/kubernetes.io/serviceaccount/ca.crt"
        )
    )
    bearer_token: Optional[str] = field(default_factory=lambda: os.getenv("K8S_BEARER_TOKEN"))
    verify_tls: bool = field(default_factory=lambda: _env_bool("K8S_VERIFY_TLS", True))

    cpu_denominator: str = field(default_factory=lambda: os.getenv("CPU_DENOMINATOR", "requests"))
    mem_denominator: str = field(default_factory=lambda: os.getenv("MEM_DENOMINATOR", "limits"))
    clip_cpu_percent: bool = field(default_factory=lambda: _env_bool("CLIP_CPU_PERCENT", False))
    include_namespaces: Set[str] = field(
        default_factory=lambda: _env_csv_set("INCLUDE_NAMESPACES", {"lstm-experiments"})
    )
    exclude_namespaces: Set[str] = field(
        default_factory=lambda: _env_csv_set("EXCLUDE_NAMESPACES", set())
    )

    target_app_label_key: str = field(default_factory=lambda: os.getenv("TARGET_APP_LABEL_KEY", "app"))
    target_app_label_value: str = field(
        default_factory=lambda: os.getenv("TARGET_APP_LABEL_VALUE", "workload-primary")
    )
    standby_pool_label_key: str = field(
        default_factory=lambda: os.getenv("STANDBY_POOL_LABEL_KEY", "standby-pool")
    )
    standby_role_label_key: str = field(
        default_factory=lambda: os.getenv("STANDBY_ROLE_LABEL_KEY", "workload-role")
    )
    standby_role_label_value: str = field(
        default_factory=lambda: os.getenv("STANDBY_ROLE_LABEL_VALUE", "standby")
    )
    standby_state_label_key: str = field(
        default_factory=lambda: os.getenv("STANDBY_STATE_LABEL_KEY", "standby-state")
    )
    standby_active_value: str = field(
        default_factory=lambda: os.getenv("STANDBY_ACTIVE_VALUE", "active")
    )
    require_ready_pods: bool = field(default_factory=lambda: _env_bool("REQUIRE_READY_PODS", True))
    exclude_terminating_pods: bool = field(
        default_factory=lambda: _env_bool("EXCLUDE_TERMINATING_PODS", True)
    )
