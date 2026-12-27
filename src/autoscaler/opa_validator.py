"""Independent OPA Rego Policy Validator client for predictive autoscaling recommendations."""

from __future__ import annotations

from dataclasses import dataclass
import json
import subprocess
from typing import Any, Dict, List, Optional
import urllib.request

from src.autoscaler.config import OPAConfig, ScalingPolicyConfig
from src.autoscaler.predictor import PredictionResult
from src.autoscaler.scaling_policy import ScalingRecommendation


@dataclass(frozen=True)
class OPAPolicyValidationResult:
    """Structured ALLOW / DENY response returned by OPA Rego evaluation."""

    validator_name: str
    policy_evaluated: bool
    allowed: Optional[bool]
    decision: str
    status: str
    reason: str
    violations: List[str]


def build_opa_input_payload(
    recommendation: ScalingRecommendation,
    prediction: PredictionResult,
    policy_cfg: ScalingPolicyConfig,
    namespace: str,
    deployment_name: str,
    now_epoch: float,
    last_scale_epoch: Optional[float] = None,
    standby_payload: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build the canonical JSON input document submitted to OPA Rego."""
    payload: Dict[str, Any] = {
        "recommendation": {
            "namespace": namespace,
            "deployment_name": deployment_name,
            "decision": recommendation.decision,
            "current_replicas": int(recommendation.current_replicas),
            "raw_desired_replicas": int(recommendation.raw_desired_replicas),
            "recommended_replicas": int(recommendation.recommended_replicas),
            "predicted_cpu_util_percent": float(prediction.predicted_cpu_util_percent),
            "target_cpu_util_percent": float(policy_cfg.target_cpu_util_percent),
            "scale_up_threshold_percent": float(policy_cfg.scale_up_threshold_percent),
            "scale_down_threshold_percent": float(policy_cfg.scale_down_threshold_percent),
            "min_replicas": int(policy_cfg.min_replicas),
            "max_replicas": int(policy_cfg.max_replicas),
            "cooldown_seconds": int(policy_cfg.cooldown_seconds),
            "now_epoch": float(now_epoch),
            "last_scale_epoch": float(last_scale_epoch) if last_scale_epoch is not None else None,
            "dry_run": bool(policy_cfg.dry_run),
        },
        "resources": {
            "per_replica_cpu_request_cores": float(policy_cfg.per_replica_cpu_request_cores),
            "per_replica_mem_request_mib": float(policy_cfg.per_replica_mem_request_mib),
            "node_allocatable_cpu_cores": float(policy_cfg.node_allocatable_cpu_cores),
            "node_allocatable_mem_mib": float(policy_cfg.node_allocatable_mem_mib),
            "max_cluster_cpu_utilization_fraction": float(policy_cfg.max_cluster_cpu_utilization_fraction),
            "max_cluster_mem_utilization_fraction": float(policy_cfg.max_cluster_mem_utilization_fraction),
        },
    }
    if standby_payload is not None:
        payload["standby"] = standby_payload
    return payload


class RegoOPAValidator:
    """Submits scaling recommendations to Open Policy Agent (HTTP REST or `opa eval`).

    Fail-closed: never hardcodes or defaults to ALLOW if OPA fails or is unreachable.
    """

    def __init__(self, opa_cfg: OPAConfig, policy_cfg: ScalingPolicyConfig) -> None:
        self.opa_cfg = opa_cfg
        self.policy_cfg = policy_cfg

    def _eval_via_http(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        assert self.opa_cfg.opa_server_url is not None
        body = json.dumps({"input": payload}).encode("utf-8")
        req = urllib.request.Request(
            self.opa_cfg.opa_server_url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.opa_cfg.timeout_sec) as resp:
            parsed = json.loads(resp.read().decode("utf-8"))
        if "result" not in parsed or not isinstance(parsed["result"], dict):
            raise RuntimeError(f"Unexpected OPA HTTP response: {parsed}")
        return parsed["result"]

    def _eval_via_cli(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if not self.opa_cfg.opa_bin_path.exists():
            raise FileNotFoundError(f"OPA binary not found: {self.opa_cfg.opa_bin_path}")
        if not self.opa_cfg.policy_path.exists():
            raise FileNotFoundError(f"OPA Rego policy not found: {self.opa_cfg.policy_path}")

        proc = subprocess.run(
            [
                str(self.opa_cfg.opa_bin_path),
                "eval",
                "--format",
                "json",
                "--data",
                str(self.opa_cfg.policy_path),
                "--stdin-input",
                self.opa_cfg.rego_query,
            ],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            timeout=self.opa_cfg.timeout_sec,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"OPA eval exited {proc.returncode}: {proc.stderr.strip()}")

        parsed = json.loads(proc.stdout)
        results = parsed.get("result", [])
        if not results:
            raise RuntimeError(f"Empty OPA eval result: {parsed}")
        exprs = results[0].get("expressions", [])
        if not exprs or not isinstance(exprs[0].get("value"), dict):
            raise RuntimeError(f"Malformed OPA expression output: {parsed}")
        return exprs[0]["value"]

    def validate_raw_payload(self, payload: Dict[str, Any]) -> OPAPolicyValidationResult:
        """Evaluate an arbitrary OPA input dict directly against the Rego policy."""
        try:
            raw_res = (
                self._eval_via_http(payload)
                if self.opa_cfg.opa_server_url
                else self._eval_via_cli(payload)
            )
            allowed = bool(raw_res.get("allow", False))
            decision = str(raw_res.get("decision", "DENY"))
            reasons = [str(r) for r in raw_res.get("reasons", [])]
            violations = [str(v) for v in raw_res.get("violations", [])]
            return OPAPolicyValidationResult(
                validator_name="RegoOPAValidator",
                policy_evaluated=True,
                allowed=allowed,
                decision=decision,
                status=f"OPA_{decision}",
                reason="; ".join(reasons) if reasons else decision,
                violations=violations,
            )
        except Exception as exc:
            # Fail-closed: never silently allow on OPA failure
            return OPAPolicyValidationResult(
                validator_name="RegoOPAValidator",
                policy_evaluated=False,
                allowed=False,
                decision="DENY",
                status="OPA_ERROR",
                reason=f"OPA evaluation failed (fail-closed): {exc}",
                violations=[str(exc)],
            )

    def validate(
        self,
        recommendation: ScalingRecommendation,
        prediction: PredictionResult,
        namespace: str,
        deployment_name: str,
        now_epoch: float,
        last_scale_epoch: Optional[float] = None,
    ) -> OPAPolicyValidationResult:
        """Convert controller recommendation to OPA input JSON and evaluate Rego policy."""
        payload = build_opa_input_payload(
            recommendation=recommendation,
            prediction=prediction,
            policy_cfg=self.policy_cfg,
            namespace=namespace,
            deployment_name=deployment_name,
            now_epoch=now_epoch,
            last_scale_epoch=last_scale_epoch,
        )
        return self.validate_raw_payload(payload)
