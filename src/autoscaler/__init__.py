"""Predictive Autoscaling Module (Stage 4: 50% CPU Target + OPA + Custom Autoscaler + Standby Pods)."""

from src.autoscaler.autoscaler import (
    AutoscalerExecutionRecord,
    CustomAutoscaler,
    DRY_RUN,
    run_stage3_pipeline,
    run_stage4_pipeline,
)
from src.autoscaler.config import (
    AutoscalerConfig,
    FEATURES_6,
    KubernetesConfig,
    OPAConfig,
    PredictorConfig,
    PrometheusConfig,
    ScalingPolicyConfig,
    StandbyConfig,
)
from src.autoscaler.k8s_actuator import (
    ActuationResult,
    DeploymentStatus,
    KubectlAppsV1Actuator,
    KubernetesActuator,
    KubernetesAPIError,
)
from src.autoscaler.opa_validator import (
    OPAPolicyValidationResult,
    RegoOPAValidator,
    build_opa_input_payload,
)
from src.autoscaler.predictor import CPUPredictor, PredictionResult
from src.autoscaler.prom_window_fetcher import (
    PromWindowFetcher,
    TelemetryWindow,
    WindowValidationError,
    load_verified_npz_window,
)
from src.autoscaler.scaling_policy import ScalingPolicyEngine, ScalingRecommendation
from src.autoscaler.standby_manager import (
    KubectlStandbyPodManager,
    StandbyLifecycleManager,
    StandbyManagerError,
    StandbyPodInfo,
    StandbyPoolStatus,
    StandbyTransitionResult,
)

__all__ = [
    "ActuationResult",
    "AutoscalerConfig",
    "AutoscalerExecutionRecord",
    "CPUPredictor",
    "CustomAutoscaler",
    "DRY_RUN",
    "DeploymentStatus",
    "FEATURES_6",
    "KubectlAppsV1Actuator",
    "KubectlStandbyPodManager",
    "KubernetesAPIError",
    "KubernetesActuator",
    "KubernetesConfig",
    "OPAConfig",
    "OPAPolicyValidationResult",
    "PredictionResult",
    "PredictorConfig",
    "PromWindowFetcher",
    "PrometheusConfig",
    "RegoOPAValidator",
    "ScalingPolicyConfig",
    "ScalingPolicyEngine",
    "ScalingRecommendation",
    "StandbyConfig",
    "StandbyLifecycleManager",
    "StandbyManagerError",
    "StandbyPodInfo",
    "StandbyPoolStatus",
    "StandbyTransitionResult",
    "TelemetryWindow",
    "WindowValidationError",
    "build_opa_input_payload",
    "load_verified_npz_window",
    "run_stage3_pipeline",
    "run_stage4_pipeline",
]
