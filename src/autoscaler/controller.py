"""Custom Controller: orchestrates window fetch -> LSTM forecast -> 50% scaling recommendation
-> OPA Rego Policy Validator -> Standby Hook (dry-run only in Stage 2).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import subprocess
import time
from typing import Optional, Protocol

import pandas as pd

from src.autoscaler.config import AutoscalerConfig
from src.autoscaler.opa_validator import OPAPolicyValidationResult, RegoOPAValidator
from src.autoscaler.predictor import CPUPredictor, PredictionResult
from src.autoscaler.prom_window_fetcher import (
    PromWindowFetcher,
    TelemetryWindow,
    load_verified_npz_window,
)
from src.autoscaler.scaling_policy import ScalingPolicyEngine, ScalingRecommendation


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
log = logging.getLogger("predictive-autoscaler-controller")


class OPAPolicyValidator(Protocol):
    """Interface for external OPA Policy Validator."""

    def validate(
        self,
        recommendation: ScalingRecommendation,
        prediction: PredictionResult,
        namespace: str,
        deployment_name: str,
        now_epoch: float,
        last_scale_epoch: Optional[float] = None,
    ) -> OPAPolicyValidationResult:
        ...


@dataclass(frozen=True)
class StandbyPodActionResult:
    """Contract returned by the Standby Pod lifecycle component (subsequent stage)."""

    component_name: str
    executed: bool
    status: str
    reason: str


class StandbyPodHook(Protocol):
    """Interface for Standby Pod warm-pool activation/deactivation (subsequent stage)."""

    def plan_standby_action(
        self,
        recommendation: ScalingRecommendation,
        namespace: str,
        deployment_name: str,
    ) -> StandbyPodActionResult:
        ...


class PendingStandbyPodHook:
    """Preserves the Standby Pod integration seam for subsequent stages."""

    def plan_standby_action(
        self,
        recommendation: ScalingRecommendation,
        namespace: str,
        deployment_name: str,
    ) -> StandbyPodActionResult:
        return StandbyPodActionResult(
            component_name="PendingStandbyPodHook",
            executed=False,
            status="PENDING_STANDBY_STAGE",
            reason="Stage 2 dry-run: standby-pod activation deferred to subsequent stage.",
        )


@dataclass(frozen=True)
class ControllerDecisionRecord:
    """Full structured output of one Custom Controller cycle with OPA validation."""

    evaluated_at_iso: str
    dry_run: bool
    namespace: str
    deployment_name: str
    container: str
    telemetry_source: str
    window_start_iso: str
    window_end_iso: str
    prediction_target_iso: str
    model_id: str
    last_observed_cpu_util_percent: float
    predicted_cpu_util_percent: float
    target_cpu_util_percent: float
    inference_latency_ms: float
    current_replicas: int
    raw_desired_replicas: int
    recommended_replicas: int
    decision: str
    reason: str
    guardrails_triggered: str
    opa_policy_evaluated: bool
    opa_allowed: Optional[bool]
    opa_policy_status: str
    opa_reason: str
    standby_pod_status: str
    actuation_executed: bool
    required_standby_count: int = 1
    standby_shortage: int = 0
    available_cpu_cores: float = 0.0
    available_mem_mib: float = 0.0


def read_current_deployment_replicas(namespace: str, deployment_name: str) -> int:
    """Read current desired replica count read-only from Kubernetes Deployment."""
    out = subprocess.check_output(
        [
            "kubectl",
            "get",
            "deployment",
            deployment_name,
            "-n",
            namespace,
            "-o",
            "jsonpath={.spec.replicas}",
        ],
        text=True,
    ).strip()
    return int(out)


class PredictiveAutoscalerController:
    """Custom Controller: Prediction -> Scaling Recommendation -> OPA Validator."""

    def __init__(
        self,
        cfg: AutoscalerConfig,
        fetcher: Optional[PromWindowFetcher] = None,
        predictor: Optional[CPUPredictor] = None,
        policy_engine: Optional[ScalingPolicyEngine] = None,
        opa_validator: Optional[OPAPolicyValidator] = None,
        standby_hook: Optional[StandbyPodHook] = None,
    ) -> None:
        self.cfg = cfg
        self.fetcher = fetcher or PromWindowFetcher(cfg.prometheus)
        self.predictor = predictor or CPUPredictor(cfg.predictor)
        self.policy_engine = policy_engine or ScalingPolicyEngine(cfg.policy)
        self.opa_validator = opa_validator or RegoOPAValidator(cfg.opa, cfg.policy)
        self.standby_hook = standby_hook or PendingStandbyPodHook()

    def evaluate_window(
        self,
        window: TelemetryWindow,
        current_replicas: int,
        now_epoch: Optional[float] = None,
        last_scale_epoch: Optional[float] = None,
    ) -> ControllerDecisionRecord:
        """Run forecast, 50%-target scaling calculation, and OPA Rego validation (dry-run)."""
        eval_epoch = time.time() if now_epoch is None else float(now_epoch)
        eval_iso = datetime.fromtimestamp(eval_epoch, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        pred = self.predictor.predict(window)
        rec = self.policy_engine.recommend(
            predicted_cpu_util_percent=pred.predicted_cpu_util_percent,
            current_replicas=current_replicas,
            now_epoch=eval_epoch,
            last_scale_epoch=last_scale_epoch,
        )
        opa_res = self.opa_validator.validate(
            recommendation=rec,
            prediction=pred,
            namespace=window.namespace,
            deployment_name=window.deployment_name,
            now_epoch=eval_epoch,
            last_scale_epoch=last_scale_epoch,
        )
        standby_res = self.standby_hook.plan_standby_action(
            recommendation=rec,
            namespace=window.namespace,
            deployment_name=window.deployment_name,
        )

        record = ControllerDecisionRecord(
            evaluated_at_iso=eval_iso,
            dry_run=bool(self.cfg.policy.dry_run),
            namespace=window.namespace,
            deployment_name=window.deployment_name,
            container=window.container,
            telemetry_source=window.source,
            window_start_iso=pred.window_start_iso,
            window_end_iso=pred.window_end_iso,
            prediction_target_iso=pred.target_iso,
            model_id=pred.model_id,
            last_observed_cpu_util_percent=pred.last_observed_cpu_util_percent,
            predicted_cpu_util_percent=pred.predicted_cpu_util_percent,
            target_cpu_util_percent=rec.target_cpu_util_percent,
            inference_latency_ms=pred.inference_latency_ms,
            current_replicas=rec.current_replicas,
            raw_desired_replicas=rec.raw_desired_replicas,
            recommended_replicas=rec.recommended_replicas,
            decision=rec.decision,
            reason=rec.reason,
            guardrails_triggered=",".join(rec.guardrails_triggered) if rec.guardrails_triggered else "none",
            opa_policy_evaluated=opa_res.policy_evaluated,
            opa_allowed=opa_res.allowed,
            opa_policy_status=opa_res.status,
            opa_reason=opa_res.reason,
            standby_pod_status=standby_res.status,
            actuation_executed=False,
        )

        log.info(
            "ts=%s | target=%s | predicted_cpu=%.4f%% | target_cpu=%.1f%% | current_replicas=%d | "
            "recommended_replicas=%d | decision=%s | opa=%s | standby=%s | reason=%s",
            record.window_end_iso,
            record.prediction_target_iso,
            record.predicted_cpu_util_percent,
            record.target_cpu_util_percent,
            record.current_replicas,
            record.recommended_replicas,
            record.decision,
            record.opa_policy_status,
            record.standby_pod_status,
            record.reason,
        )
        return record

    def run_once(
        self,
        current_replicas: Optional[int] = None,
        end_ts: Optional[int] = None,
        npz_path: Optional[Path] = None,
        last_scale_epoch: Optional[float] = None,
    ) -> ControllerDecisionRecord:
        """Fetch validated 10-step window and emit OPA-validated dry-run recommendation."""
        if npz_path is not None:
            window = load_verified_npz_window(
                npz_path=npz_path,
                namespace=self.cfg.prometheus.namespace,
                deployment_name=self.cfg.prometheus.deployment_name,
                container=self.cfg.prometheus.container,
                expected_features=self.cfg.predictor.expected_features,
                seq_length=self.cfg.predictor.seq_length,
                interval_sec=self.cfg.predictor.interval_sec,
            )
        else:
            window = self.fetcher.fetch_latest_window(end_ts=end_ts)

        replicas = (
            current_replicas
            if current_replicas is not None
            else read_current_deployment_replicas(self.cfg.prometheus.namespace, self.cfg.prometheus.deployment_name)
        )
        record = self.evaluate_window(
            window=window,
            current_replicas=replicas,
            last_scale_epoch=last_scale_epoch,
        )

        self.cfg.decision_log_dir.mkdir(parents=True, exist_ok=True)
        out_json = self.cfg.decision_log_dir / "stage2_opa_dry_run_decision.json"
        out_csv = self.cfg.decision_log_dir / "stage2_opa_dry_run_decisions.csv"
        out_json.write_text(json.dumps(asdict(record), indent=2), encoding="utf-8")

        row_df = pd.DataFrame([asdict(record)])
        if out_csv.exists():
            prev_df = pd.read_csv(out_csv)
            row_df = pd.concat([prev_df, row_df], ignore_index=True)
        row_df.to_csv(out_csv, index=False)
        return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 Predictive Autoscaler Dry-Run Controller (50% Target + OPA)")
    parser.add_argument("--end-ts", type=int, default=None, help="Optional Unix epoch end timestamp for Prometheus query")
    parser.add_argument("--npz", type=Path, default=None, help="Optional validated L=10 NPZ telemetry path")
    parser.add_argument("--current-replicas", type=int, default=None, help="Optional override for read-only replica count")
    parser.add_argument("--min-scrapes", type=int, default=None, help="Override min_scrapes_per_bin for Prometheus fetch")
    args = parser.parse_args()

    cfg = AutoscalerConfig()
    if args.min_scrapes is not None:
        cfg = replace(cfg, prometheus=replace(cfg.prometheus, min_scrapes_per_bin=args.min_scrapes))

    controller = PredictiveAutoscalerController(cfg)
    record = controller.run_once(
        current_replicas=args.current_replicas,
        end_ts=args.end_ts,
        npz_path=args.npz,
    )
    print(json.dumps(asdict(record), indent=2))


if __name__ == "__main__":
    main()
