"""Custom Autoscaler: validates OPA ALLOW and executes Kubernetes Deployment scaling (dry-run guarded)."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from src.autoscaler.config import AutoscalerConfig
from src.autoscaler.controller import (
    ControllerDecisionRecord,
    PredictiveAutoscalerController,
)
from src.autoscaler.k8s_actuator import (
    DeploymentStatus,
    KubectlAppsV1Actuator,
    KubernetesActuator,
    KubernetesAPIError,
)
from src.autoscaler.opa_validator import OPAPolicyValidationResult
from src.autoscaler.prom_window_fetcher import load_verified_npz_window
from src.autoscaler.standby_manager import (
    KubectlStandbyPodManager,
    StandbyLifecycleManager,
    StandbyManagerError,
    StandbyPlan,
    StandbyTransitionResult,
    calculate_required_standby_count,
)


log = logging.getLogger("predictive-autoscaler-custom-autoscaler")

DRY_RUN: bool = True
_VALID_DECISIONS = {"SCALE_UP", "SCALE_DOWN", "HOLD", "HOLD_COOLDOWN", "HOLD_GUARDRAIL"}


@dataclass(frozen=True)
class AutoscalerExecutionRecord:
    """Full audit record linking Controller -> OPA -> Custom Autoscaler -> K8s Actuator."""

    executed_at_iso: str
    dry_run: bool
    namespace: str
    deployment_name: str
    container: str
    telemetry_source: str
    window_start_iso: str
    window_end_iso: str
    prediction_target_iso: str
    model_id: str
    predicted_cpu_util_percent: float
    target_cpu_util_percent: float
    controller_decision: str
    controller_current_replicas: int
    raw_desired_replicas: int
    requested_replicas: int
    opa_policy_evaluated: bool
    opa_allowed: Optional[bool]
    opa_policy_status: str
    opa_reason: str
    k8s_previous_replicas: Optional[int]
    k8s_resulting_replicas: Optional[int]
    k8s_ready_replicas: Optional[int]
    k8s_available_replicas: Optional[int]
    k8s_verified: bool
    execution_action: str
    execution_status: str
    actuation_executed: bool
    command_preview: str
    standby_pod_status: str
    reason: str
    standby_action: str = "STANDBY_NONE"
    standby_previous_state: str = "UNKNOWN"
    standby_new_state: str = "UNKNOWN"
    standby_ready_replicas: int = 0
    standby_active_traffic_pods: int = 0
    standby_traffic_isolated: bool = True
    standby_executed: bool = False
    standby_command_preview: str = "none"
    standby_reason: str = ""
    required_standby_count: int = 0
    standby_shortage: int = 0
    standby_replenishment_action: str = "STANDBY_REPLENISH_NONE"
    standby_replenishment_executed: bool = False
    standby_replenishment_reason: str = ""
    available_cpu_cores: float = 0.0
    available_mem_mib: float = 0.0


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class CustomAutoscaler:
    """Enforces OPA ALLOW + replica bounds and delegates scaling to KubernetesActuator."""

    def __init__(
        self,
        cfg: Optional[AutoscalerConfig] = None,
        actuator: Optional[KubernetesActuator] = None,
        standby_manager: Optional[StandbyLifecycleManager] = None,
        dry_run: bool = DRY_RUN,
    ) -> None:
        self.cfg = cfg or AutoscalerConfig()
        self.actuator = actuator or KubectlAppsV1Actuator(self.cfg.kubernetes)
        self.standby_manager = standby_manager or KubectlStandbyPodManager(self.cfg.standby)
        self.dry_run = bool(dry_run)

    def _validate_recommendation(
        self,
        record: Optional[ControllerDecisionRecord],
    ) -> Optional[str]:
        if not isinstance(record, ControllerDecisionRecord):
            return "Missing or invalid ControllerDecisionRecord object."
        if not record.namespace or not record.deployment_name:
            return "Missing namespace or deployment_name in recommendation."
        if record.decision not in _VALID_DECISIONS:
            return f"Invalid controller decision '{record.decision}'."
        if (
            not isinstance(record.current_replicas, int)
            or isinstance(record.current_replicas, bool)
            or record.current_replicas < 1
        ):
            return f"Invalid current_replicas: {record.current_replicas!r}."
        if (
            not isinstance(record.recommended_replicas, int)
            or isinstance(record.recommended_replicas, bool)
            or record.recommended_replicas < 1
        ):
            return f"Invalid recommended_replicas: {record.recommended_replicas!r}."
        if record.decision == "SCALE_UP" and record.recommended_replicas <= record.current_replicas:
            return (
                f"Inconsistent SCALE_UP recommendation: recommended_replicas ({record.recommended_replicas}) "
                f"<= current_replicas ({record.current_replicas})."
            )
        if record.decision == "SCALE_DOWN" and record.recommended_replicas >= record.current_replicas:
            return (
                f"Inconsistent SCALE_DOWN recommendation: recommended_replicas ({record.recommended_replicas}) "
                f">= current_replicas ({record.current_replicas})."
            )
        if record.decision in {"HOLD", "HOLD_COOLDOWN", "HOLD_GUARDRAIL"} and (
            record.recommended_replicas != record.current_replicas
        ):
            return (
                f"Inconsistent {record.decision} recommendation: recommended_replicas ({record.recommended_replicas}) "
                f"!= current_replicas ({record.current_replicas})."
            )
        return None

    def _verify_opa_gate(
        self,
        record: ControllerDecisionRecord,
        opa_result: Optional[OPAPolicyValidationResult],
    ) -> tuple[bool, str, str]:
        """Fail-closed OPA ALLOW verification. Returns (ok, execution_status, detail_reason)."""
        if opa_result is not None:
            if not opa_result.policy_evaluated or opa_result.status == "OPA_ERROR":
                return (
                    False,
                    "REJECTED_OPA_ERROR",
                    f"OPA evaluation error (fail-closed): {opa_result.reason}",
                )
            if not opa_result.allowed or opa_result.decision != "ALLOW" or opa_result.status != "OPA_ALLOW":
                return (
                    False,
                    "REJECTED_OPA_DENY",
                    f"OPA denied scaling request ({opa_result.status}): {opa_result.reason}",
                )
            if (
                not record.opa_policy_evaluated
                or record.opa_allowed is not True
                or record.opa_policy_status != "OPA_ALLOW"
            ):
                return (
                    False,
                    "REJECTED_POLICY_MISMATCH",
                    "Controller record OPA status does not match explicit OPA ALLOW result.",
                )

        if record.opa_policy_status == "OPA_ERROR":
            return (
                False,
                "REJECTED_OPA_ERROR",
                f"OPA evaluation error in controller record: {record.opa_reason}",
            )
        if record.opa_policy_evaluated is not True or record.opa_allowed is None:
            return (
                False,
                "REJECTED_MISSING_POLICY",
                f"Missing OPA policy evaluation (status={record.opa_policy_status}).",
            )
        if record.opa_allowed is not True or record.opa_policy_status != "OPA_ALLOW":
            return (
                False,
                "REJECTED_OPA_DENY",
                f"OPA denied scaling request ({record.opa_policy_status}): {record.opa_reason}",
            )
        return True, "OPA_ALLOW", record.opa_reason

    def _build_rejected_record(
        self,
        ts_iso: str,
        effective_dry_run: bool,
        record: Optional[ControllerDecisionRecord],
        opa_result: Optional[OPAPolicyValidationResult],
        exec_status: str,
        reason: str,
        k8s_state: Optional[DeploymentStatus] = None,
    ) -> AutoscalerExecutionRecord:
        ns = record.namespace if record else self.cfg.prometheus.namespace
        dep = record.deployment_name if record else self.cfg.prometheus.deployment_name
        ctr = record.container if record else self.cfg.prometheus.container
        opa_eval = (
            opa_result.policy_evaluated
            if opa_result is not None
            else (bool(record.opa_policy_evaluated) if record else False)
        )
        opa_allowed = (
            opa_result.allowed
            if opa_result is not None
            else (record.opa_allowed if record else False)
        )
        opa_status = (
            opa_result.status
            if opa_result is not None
            else (record.opa_policy_status if record else "OPA_MISSING")
        )
        opa_reason = (
            opa_result.reason
            if opa_result is not None
            else (record.opa_reason if record else reason)
        )
        return AutoscalerExecutionRecord(
            executed_at_iso=ts_iso,
            dry_run=effective_dry_run,
            namespace=ns,
            deployment_name=dep,
            container=ctr,
            telemetry_source=record.telemetry_source if record else "invalid",
            window_start_iso=record.window_start_iso if record else "",
            window_end_iso=record.window_end_iso if record else "",
            prediction_target_iso=record.prediction_target_iso if record else "",
            model_id=record.model_id if record else "",
            predicted_cpu_util_percent=record.predicted_cpu_util_percent if record else 0.0,
            target_cpu_util_percent=record.target_cpu_util_percent if record else self.cfg.policy.target_cpu_util_percent,
            controller_decision=record.decision if record else "INVALID",
            controller_current_replicas=record.current_replicas if record else 0,
            raw_desired_replicas=record.raw_desired_replicas if record else 0,
            requested_replicas=record.recommended_replicas if record else 0,
            opa_policy_evaluated=opa_eval,
            opa_allowed=opa_allowed,
            opa_policy_status=opa_status,
            opa_reason=opa_reason,
            k8s_previous_replicas=k8s_state.spec_replicas if k8s_state else None,
            k8s_resulting_replicas=k8s_state.spec_replicas if k8s_state else None,
            k8s_ready_replicas=k8s_state.ready_replicas if k8s_state else None,
            k8s_available_replicas=k8s_state.available_replicas if k8s_state else None,
            k8s_verified=False,
            execution_action="BLOCKED",
            execution_status=exec_status,
            actuation_executed=False,
            command_preview="none (blocked before actuation)",
            standby_pod_status="STANDBY_BLOCKED",
            reason=reason,
            standby_action="STANDBY_BLOCKED",
            standby_previous_state="UNKNOWN",
            standby_new_state="INACTIVE_ISOLATED",
            standby_ready_replicas=0,
            standby_active_traffic_pods=0,
            standby_traffic_isolated=True,
            standby_executed=False,
            standby_command_preview="none (blocked before standby coordination)",
            standby_reason=reason,
        )

    def execute(
        self,
        decision_record: Optional[ControllerDecisionRecord],
        opa_result: Optional[OPAPolicyValidationResult] = None,
    ) -> AutoscalerExecutionRecord:
        """Validate recommendation + OPA ALLOW, read Deployment replicas, and execute or dry-run."""
        ts_iso = _utc_now_iso()
        rec_dry = decision_record.dry_run if isinstance(decision_record, ControllerDecisionRecord) else True
        effective_dry_run = bool(self.dry_run or self.cfg.policy.dry_run or rec_dry)

        # 1. Recommendation integrity check
        rec_err = self._validate_recommendation(decision_record)
        if rec_err is not None:
            log.warning("Autoscaler rejected invalid recommendation: %s", rec_err)
            return self._build_rejected_record(
                ts_iso,
                effective_dry_run,
                decision_record if isinstance(decision_record, ControllerDecisionRecord) else None,
                opa_result,
                "REJECTED_INVALID_RECOMMENDATION",
                rec_err,
            )

        assert decision_record is not None

        # 2. Explicit OPA ALLOW gate (never bypass OPA)
        opa_ok, opa_fail_status, opa_detail = self._verify_opa_gate(decision_record, opa_result)
        if not opa_ok:
            log.warning(
                "ts=%s | target=%s/%s | status=%s | requested=%d | reason=%s",
                ts_iso,
                decision_record.namespace,
                decision_record.deployment_name,
                opa_fail_status,
                decision_record.recommended_replicas,
                opa_detail,
            )
            return self._build_rejected_record(
                ts_iso,
                effective_dry_run,
                decision_record,
                opa_result,
                opa_fail_status,
                opa_detail,
            )

        # 3. Validate requested replicas against configured min/max limits
        req_replicas = decision_record.recommended_replicas
        min_r = self.cfg.policy.min_replicas
        max_r = self.cfg.policy.max_replicas
        if req_replicas < min_r or req_replicas > max_r:
            bounds_msg = (
                f"Requested replicas ({req_replicas}) outside configured limits [{min_r}, {max_r}]."
            )
            log.warning("ts=%s | REJECTED_REPLICA_BOUNDS | %s", ts_iso, bounds_msg)
            return self._build_rejected_record(
                ts_iso,
                effective_dry_run,
                decision_record,
                opa_result,
                "REJECTED_REPLICA_BOUNDS",
                bounds_msg,
            )

        # 4. Read live primary Deployment replicas and standby pool state
        try:
            k8s_state = self.actuator.get_deployment_status(
                decision_record.namespace,
                decision_record.deployment_name,
            )
        except KubernetesAPIError as exc:
            err_msg = f"Failed to read live Deployment replicas: {exc}"
            log.error("ts=%s | K8S_API_ERROR | %s", ts_iso, err_msg)
            return self._build_rejected_record(
                ts_iso,
                effective_dry_run,
                decision_record,
                opa_result,
                "K8S_API_ERROR",
                err_msg,
            )

        standby_err: Optional[str] = None
        try:
            standby_pool = self.standby_manager.get_standby_status()
            active_standby_now = len(standby_pool.active_traffic_pods)
            inactive_ready_standby = sum(
                1 for p in standby_pool.pods if p.name in standby_pool.inactive_warm_pods and p.ready
            )
        except (StandbyManagerError, ValueError) as exc:
            standby_pool = None
            active_standby_now = 0
            inactive_ready_standby = 0
            standby_err = str(exc)

        if hasattr(self.standby_manager, "get_available_cluster_resources"):
            try:
                avail_cpu, avail_mem = self.standby_manager.get_available_cluster_resources(self.cfg.policy)
            except (StandbyManagerError, ValueError):
                avail_cpu = self.cfg.policy.node_allocatable_cpu_cores * self.cfg.policy.max_cluster_cpu_utilization_fraction
                avail_mem = self.cfg.policy.node_allocatable_mem_mib * self.cfg.policy.max_cluster_mem_utilization_fraction
        else:
            avail_cpu = self.cfg.policy.node_allocatable_cpu_cores * self.cfg.policy.max_cluster_cpu_utilization_fraction
            avail_mem = self.cfg.policy.node_allocatable_mem_mib * self.cfg.policy.max_cluster_mem_utilization_fraction

        current_total_active = k8s_state.spec_replicas + active_standby_now

        # Standby-first capacity allocation: prefer activating warm ready standby pods
        # before creating cold replicas on Deployment/workload-primary, and drain standby first on scale-down.
        if decision_record.decision == "SCALE_UP":
            additional_needed = max(0, req_replicas - current_total_active)
            standby_to_add = min(additional_needed, inactive_ready_standby)
            cold_to_add = additional_needed - standby_to_add
            target_primary_replicas = min(max_r, k8s_state.spec_replicas + cold_to_add)
            target_active_standby = min(self.cfg.standby.max_standby_replicas, active_standby_now + standby_to_add)
        elif decision_record.decision == "SCALE_DOWN":
            excess = max(0, current_total_active - req_replicas)
            standby_to_drop = min(excess, active_standby_now)
            cold_to_drop = excess - standby_to_drop
            target_primary_replicas = max(min_r, k8s_state.spec_replicas - cold_to_drop)
            target_active_standby = max(0, active_standby_now - standby_to_drop)
        else:
            target_primary_replicas = k8s_state.spec_replicas
            target_active_standby = active_standby_now

        # 5. Coordinate standby activation/deactivation (first on scale-up & scale-down) and primary scaling
        standby_res: Optional[StandbyTransitionResult] = None
        if standby_err is None:
            try:
                standby_res = self.standby_manager.coordinate(
                    decision=decision_record.decision,
                    current_replicas=current_total_active,
                    recommended_replicas=req_replicas,
                    opa_allowed=decision_record.opa_allowed,
                    opa_policy_status=decision_record.opa_policy_status,
                    dry_run=effective_dry_run,
                    desired_active_standby=target_active_standby,
                )
            except TypeError:
                # Backward compatibility for simple Stage 3 stub doubles without desired_active_standby kwarg
                standby_res = self.standby_manager.coordinate(
                    decision=decision_record.decision,
                    current_replicas=current_total_active,
                    recommended_replicas=req_replicas,
                    opa_allowed=decision_record.opa_allowed,
                    opa_policy_status=decision_record.opa_policy_status,
                    dry_run=effective_dry_run,
                )
            except (StandbyManagerError, ValueError) as exc:
                standby_err = str(exc)

        if standby_res is not None:
            standby_status = standby_res.status
            standby_action = standby_res.action
            standby_prev = standby_res.previous_state
            standby_new = standby_res.new_state
            standby_ready = standby_res.ready_replicas
            standby_active = standby_res.active_traffic_pods
            standby_isolated = standby_res.traffic_isolated
            standby_executed = standby_res.executed
            standby_cmd = standby_res.command_preview
            standby_reason = standby_res.reason
        else:
            standby_status = "STANDBY_API_ERROR"
            standby_action = "STANDBY_ERROR"
            standby_prev = "UNKNOWN"
            standby_new = "UNKNOWN"
            standby_ready = 0
            standby_active = 0
            standby_isolated = True
            standby_executed = False
            standby_cmd = "none (standby coordination error)"
            standby_reason = f"Standby coordination failed: {standby_err}"
            log.error("ts=%s | STANDBY_API_ERROR | %s", ts_iso, standby_reason)

        try:
            act_res = self.actuator.apply_replica_change(
                namespace=decision_record.namespace,
                deployment_name=decision_record.deployment_name,
                target_replicas=target_primary_replicas,
                dry_run=effective_dry_run,
                current_state=k8s_state,
            )
        except (KubernetesAPIError, ValueError) as exc:
            err_msg = f"Kubernetes actuation failed: {exc}"
            log.error("ts=%s | K8S_API_ERROR | %s", ts_iso, err_msg)
            return self._build_rejected_record(
                ts_iso,
                effective_dry_run,
                decision_record,
                opa_result,
                "K8S_API_ERROR",
                err_msg,
                k8s_state=k8s_state,
            )

        # 6. Dynamic standby pool calculation & replenishment (after promotion / scaling)
        post_active_replicas = (
            (act_res.resulting_replicas or k8s_state.spec_replicas) + standby_active
            if not effective_dry_run
            else req_replicas
        )
        added_active_in_live = max(0, post_active_replicas - current_total_active) if not effective_dry_run else 0
        rem_cpu = max(0.0, avail_cpu - added_active_in_live * self.cfg.policy.per_replica_cpu_request_cores)
        rem_mem = max(0.0, avail_mem - added_active_in_live * self.cfg.policy.per_replica_mem_request_mib)
        post_inactive_ready = (
            max(0, inactive_ready_standby - max(0, standby_active - active_standby_now))
            if not effective_dry_run
            else max(0, inactive_ready_standby - max(0, target_active_standby - active_standby_now))
        )
        standby_plan: StandbyPlan = calculate_required_standby_count(
            current_active_replicas=post_active_replicas,
            required_active_replicas=req_replicas,
            ready_inactive_standby=post_inactive_ready,
            current_active_standby=standby_active,
            predicted_cpu_util_percent=decision_record.predicted_cpu_util_percent,
            policy_cfg=self.cfg.policy,
            standby_cfg=self.cfg.standby,
            available_cpu_cores=rem_cpu,
            available_mem_mib=rem_mem,
        )

        repl_action = "STANDBY_REPLENISH_NONE"
        repl_executed = False
        repl_reason = standby_plan.reason
        if standby_err is None and hasattr(self.standby_manager, "replenish"):
            try:
                repl_res = self.standby_manager.replenish(
                    required_inactive_standby=standby_plan.required_standby_count,
                    opa_allowed=decision_record.opa_allowed,
                    opa_policy_status=decision_record.opa_policy_status,
                    dry_run=effective_dry_run,
                )
                repl_action = repl_res.action
                repl_executed = repl_res.executed
                repl_reason = (
                    f"{repl_res.reason} | {standby_plan.reason}"
                    if standby_plan.standby_shortage > 0
                    else repl_res.reason
                )
                standby_ready = repl_res.ready_replicas if repl_res.executed else standby_ready
            except (StandbyManagerError, ValueError) as exc:
                # Replenishment failure must never undo a successful active pod promotion
                repl_action = "STANDBY_REPLENISH_ERROR"
                repl_executed = False
                repl_reason = f"Standby replenishment failed (active capacity preserved): {exc}"
                log.warning("ts=%s | %s", ts_iso, repl_reason)

        exec_record = AutoscalerExecutionRecord(
            executed_at_iso=act_res.timestamp_iso,
            dry_run=act_res.dry_run,
            namespace=decision_record.namespace,
            deployment_name=decision_record.deployment_name,
            container=decision_record.container,
            telemetry_source=decision_record.telemetry_source,
            window_start_iso=decision_record.window_start_iso,
            window_end_iso=decision_record.window_end_iso,
            prediction_target_iso=decision_record.prediction_target_iso,
            model_id=decision_record.model_id,
            predicted_cpu_util_percent=decision_record.predicted_cpu_util_percent,
            target_cpu_util_percent=decision_record.target_cpu_util_percent,
            controller_decision=decision_record.decision,
            controller_current_replicas=decision_record.current_replicas,
            raw_desired_replicas=decision_record.raw_desired_replicas,
            requested_replicas=req_replicas,
            opa_policy_evaluated=decision_record.opa_policy_evaluated,
            opa_allowed=decision_record.opa_allowed,
            opa_policy_status=decision_record.opa_policy_status,
            opa_reason=decision_record.opa_reason,
            k8s_previous_replicas=act_res.previous_replicas,
            k8s_resulting_replicas=act_res.resulting_replicas,
            k8s_ready_replicas=act_res.ready_replicas,
            k8s_available_replicas=act_res.available_replicas,
            k8s_verified=act_res.verified,
            execution_action=act_res.action,
            execution_status=act_res.status,
            actuation_executed=act_res.executed,
            command_preview=act_res.command_preview,
            standby_pod_status=standby_status,
            reason=act_res.reason,
            standby_action=standby_action,
            standby_previous_state=standby_prev,
            standby_new_state=standby_new,
            standby_ready_replicas=standby_ready,
            standby_active_traffic_pods=standby_active,
            standby_traffic_isolated=standby_isolated,
            standby_executed=standby_executed,
            standby_command_preview=standby_cmd,
            standby_reason=standby_reason,
            required_standby_count=standby_plan.required_standby_count,
            standby_shortage=standby_plan.standby_shortage,
            standby_replenishment_action=repl_action,
            standby_replenishment_executed=repl_executed,
            standby_replenishment_reason=repl_reason,
            available_cpu_cores=standby_plan.available_cpu_cores,
            available_mem_mib=standby_plan.available_mem_mib,
        )

        log.info(
            "ts=%s | deployment=%s/%s | prev_replicas=%s | requested=%d | opa=%s | action=%s | "
            "status=%s | resulting=%s | ready=%s | standby=%s | standby_isolated=%s | dry_run=%s | executed=%s",
            exec_record.executed_at_iso,
            exec_record.namespace,
            exec_record.deployment_name,
            exec_record.k8s_previous_replicas,
            exec_record.requested_replicas,
            exec_record.opa_policy_status,
            exec_record.execution_action,
            exec_record.execution_status,
            exec_record.k8s_resulting_replicas,
            exec_record.k8s_ready_replicas,
            exec_record.standby_pod_status,
            exec_record.standby_traffic_isolated,
            exec_record.dry_run,
            exec_record.actuation_executed,
        )
        return exec_record


def run_stage3_pipeline(
    cfg: Optional[AutoscalerConfig] = None,
    npz_path: Optional[Path] = None,
    end_ts: Optional[int] = None,
    current_replicas: Optional[int] = None,
    last_scale_epoch: Optional[float] = None,
    controller: Optional[PredictiveAutoscalerController] = None,
    autoscaler: Optional[CustomAutoscaler] = None,
    save_outputs: bool = True,
) -> AutoscalerExecutionRecord:
    """Run Custom Controller -> OPA Policy Validator -> Custom Autoscaler (dry-run)."""
    active_cfg = cfg or AutoscalerConfig()
    if not active_cfg.policy.dry_run:
        raise ValueError("Stage 3 dry-run pipeline requires cfg.policy.dry_run=True.")

    ctrl = controller or PredictiveAutoscalerController(active_cfg)
    ascaler = autoscaler or CustomAutoscaler(active_cfg, dry_run=DRY_RUN)

    if npz_path is not None:
        window = load_verified_npz_window(
            npz_path=npz_path,
            namespace=active_cfg.prometheus.namespace,
            deployment_name=active_cfg.prometheus.deployment_name,
            container=active_cfg.prometheus.container,
            expected_features=active_cfg.predictor.expected_features,
            seq_length=active_cfg.predictor.seq_length,
            interval_sec=active_cfg.predictor.interval_sec,
        )
    else:
        window = ctrl.fetcher.fetch_latest_window(end_ts=end_ts)

    if current_replicas is not None:
        live_replicas = current_replicas
    else:
        primary_spec = ascaler.actuator.get_deployment_status(
            active_cfg.prometheus.namespace,
            active_cfg.prometheus.deployment_name,
        ).spec_replicas
        try:
            standby_pool = ascaler.standby_manager.get_standby_status()
            active_standby = len(standby_pool.active_traffic_pods)
        except StandbyManagerError:
            active_standby = 0
        live_replicas = primary_spec + active_standby

    controller_record = ctrl.evaluate_window(
        window=window,
        current_replicas=live_replicas,
        last_scale_epoch=last_scale_epoch,
    )
    exec_record = ascaler.execute(controller_record)

    if save_outputs:
        active_cfg.decision_log_dir.mkdir(parents=True, exist_ok=True)
        out_json = active_cfg.decision_log_dir / "stage3_autoscaler_dry_run.json"
        out_csv = active_cfg.decision_log_dir / "stage3_autoscaler_dry_run.csv"
        out_json.write_text(json.dumps(asdict(exec_record), indent=2), encoding="utf-8")

        row_df = pd.DataFrame([asdict(exec_record)])
        if out_csv.exists():
            prev_df = pd.read_csv(out_csv)
            row_df = pd.concat([prev_df, row_df], ignore_index=True)
        row_df.to_csv(out_csv, index=False)

    return exec_record


def run_stage4_pipeline(
    cfg: Optional[AutoscalerConfig] = None,
    npz_path: Optional[Path] = None,
    end_ts: Optional[int] = None,
    current_replicas: Optional[int] = None,
    last_scale_epoch: Optional[float] = None,
    controller: Optional[PredictiveAutoscalerController] = None,
    autoscaler: Optional[CustomAutoscaler] = None,
    save_outputs: bool = True,
) -> AutoscalerExecutionRecord:
    """Run Custom Controller -> OPA -> Custom Autoscaler + Standby Pod coordination (dry-run)."""
    active_cfg = cfg or AutoscalerConfig()
    exec_record = run_stage3_pipeline(
        cfg=active_cfg,
        npz_path=npz_path,
        end_ts=end_ts,
        current_replicas=current_replicas,
        last_scale_epoch=last_scale_epoch,
        controller=controller,
        autoscaler=autoscaler,
        save_outputs=False,
    )
    if save_outputs:
        active_cfg.decision_log_dir.mkdir(parents=True, exist_ok=True)
        out_json = active_cfg.decision_log_dir / "stage4_standby_dry_run.json"
        out_csv = active_cfg.decision_log_dir / "stage4_standby_dry_run.csv"
        out_json.write_text(json.dumps(asdict(exec_record), indent=2), encoding="utf-8")

        row_df = pd.DataFrame([asdict(exec_record)])
        if out_csv.exists():
            prev_df = pd.read_csv(out_csv)
            row_df = pd.concat([prev_df, row_df], ignore_index=True)
        row_df.to_csv(out_csv, index=False)
    return exec_record


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Predictive Autoscaler Pipeline (Controller -> OPA -> Custom Autoscaler + Standby Dry-Run)"
    )
    parser.add_argument("--end-ts", type=int, default=None, help="Optional Unix epoch end timestamp for Prometheus")
    parser.add_argument("--npz", type=Path, default=None, help="Optional validated L=10 NPZ telemetry path")
    parser.add_argument("--current-replicas", type=int, default=None, help="Optional override for Deployment replicas")
    parser.add_argument("--min-scrapes", type=int, default=None, help="Override min_scrapes_per_bin for Prometheus")
    parser.add_argument("--stage4", action="store_true", help="Save outputs to stage4_standby_dry_run.*")
    args = parser.parse_args()

    cfg = AutoscalerConfig()
    if args.min_scrapes is not None:
        cfg = replace(cfg, prometheus=replace(cfg.prometheus, min_scrapes_per_bin=args.min_scrapes))

    if args.stage4:
        result = run_stage4_pipeline(
            cfg=cfg,
            npz_path=args.npz,
            end_ts=args.end_ts,
            current_replicas=args.current_replicas,
        )
    else:
        result = run_stage3_pipeline(
            cfg=cfg,
            npz_path=args.npz,
            end_ts=args.end_ts,
            current_replicas=args.current_replicas,
        )
    print(json.dumps(asdict(result), indent=2))


if __name__ == "__main__":
    main()
