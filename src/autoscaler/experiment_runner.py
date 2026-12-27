"""Stage 5 Integrated Experiment Runner & Readiness Verifier (Prometheus -> LSTM -> OPA -> Autoscaler -> K8s)."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import time
from typing import Any, Dict, Optional

import pandas as pd

from src.autoscaler.autoscaler import AutoscalerExecutionRecord, CustomAutoscaler
from src.autoscaler.config import AutoscalerConfig, FEATURES_6, ROOT_DIR
from src.autoscaler.controller import PredictiveAutoscalerController
from src.autoscaler.k8s_actuator import KubectlAppsV1Actuator, KubernetesActuator
from src.autoscaler.prom_window_fetcher import WindowValidationError, load_verified_npz_window
from src.autoscaler.standby_manager import KubectlStandbyPodManager, StandbyLifecycleManager


log = logging.getLogger("predictive-autoscaler-experiment")


@dataclass(frozen=True)
class ExperimentReadinessReport:
    """Verification snapshot confirming all Stage 5 components are ready for the 150-minute run."""

    checked_at_iso: str
    ready_for_experiment: bool
    prometheus_ok: bool
    prometheus_latest_bin_complete: bool
    prometheus_latest_bin_scrapes: int
    window_start_iso: str
    window_end_iso: str
    prediction_target_iso: str
    min_scrape_count_observed: int
    latest_actual_cpu_util_percent: float
    predicted_cpu_util_percent: float
    opa_ok: bool
    opa_policy_status: str
    primary_deployment_replicas: int
    primary_deployment_ready: int
    standby_deployment_replicas: int
    standby_deployment_ready: int
    standby_lifecycle_state: str
    standby_traffic_isolated: bool
    service_endpoint_count: int
    target_cpu_util_percent: float
    scale_up_threshold_percent: float
    scale_down_threshold_percent: float
    cooldown_seconds: int
    min_replicas: int
    max_replicas: int
    notes: str


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _probe_latest_prometheus_bin(ctrl: PredictiveAutoscalerController, cfg: AutoscalerConfig) -> tuple[bool, int, float]:
    """Query the most recent completed 15m bin across all active pods and all 6 features (non-throwing)."""
    aligned_end = (int(time.time()) // cfg.prometheus.interval_sec) * cfg.prometheus.interval_sec
    try:
        bin_res = ctrl.fetcher.fetch_single_bin(aligned_end)
        latest_cpu = float(bin_res.feature_values.get("cpu_util_percent", 0.0))
        min_cnt = int(bin_res.min_scrape_count_15m)
        return (min_cnt >= cfg.prometheus.min_scrapes_per_bin), min_cnt, latest_cpu
    except Exception:
        return False, 0, 0.0


def check_experiment_readiness(
    cfg: Optional[AutoscalerConfig] = None,
    controller: Optional[PredictiveAutoscalerController] = None,
    actuator: Optional[KubernetesActuator] = None,
    standby_manager: Optional[StandbyLifecycleManager] = None,
) -> ExperimentReadinessReport:
    """Verify Prometheus, LSTM, OPA, Deployment, Service endpoints, and Standby readiness (read-only)."""
    active_cfg = cfg or AutoscalerConfig()
    ctrl = controller or PredictiveAutoscalerController(active_cfg)
    act = actuator or KubectlAppsV1Actuator(active_cfg.kubernetes)
    sbm = standby_manager or KubectlStandbyPodManager(active_cfg.standby)

    primary_state = act.get_deployment_status(
        active_cfg.prometheus.namespace,
        active_cfg.prometheus.deployment_name,
    )
    standby_pool = sbm.get_standby_status()
    endpoints = (
        act.get_service_endpoints(active_cfg.prometheus.namespace, active_cfg.standby.service_name)
        if hasattr(act, "get_service_endpoints")
        else []
    )
    active_capacity = primary_state.spec_replicas + len(standby_pool.active_traffic_pods)

    prom_err: Optional[str] = None
    try:
        window = ctrl.fetcher.fetch_latest_window()
        min_scrapes = (
            min(min(step.values()) for step in window.scrape_counts_per_step)
            if window.scrape_counts_per_step
            else 0
        )
        prom_ok = bool(window.X.shape == (1, 10, 6) and min_scrapes >= active_cfg.prometheus.min_scrapes_per_bin)
        latest_bin_ok, latest_bin_scrapes = prom_ok, int(min_scrapes)
        latest_cpu = float(window.last_observed_cpu_util_percent)
    except WindowValidationError as exc:
        prom_err = str(exc)
        prom_ok = False
        min_scrapes = 0
        latest_bin_ok, latest_bin_scrapes, latest_cpu = _probe_latest_prometheus_bin(ctrl, active_cfg)
        # Validate prediction + OPA using the verified saved L=10 sequence while reporting Prometheus gap honestly
        fallback_npz = ROOT_DIR / "outputs" / "k8s_live_collection" / "workload_primary" / "workload_primary_sequence_L10.npz"
        window = load_verified_npz_window(
            npz_path=fallback_npz,
            namespace=active_cfg.prometheus.namespace,
            deployment_name=active_cfg.prometheus.deployment_name,
            container=active_cfg.prometheus.container,
            expected_features=active_cfg.predictor.expected_features,
            seq_length=active_cfg.predictor.seq_length,
            interval_sec=active_cfg.predictor.interval_sec,
        )

    ctrl_rec = ctrl.evaluate_window(window=window, current_replicas=active_capacity)

    opa_ok = bool(ctrl_rec.opa_policy_evaluated and ctrl_rec.opa_policy_status in {"OPA_ALLOW", "OPA_DENY"})
    standby_ok = bool(
        standby_pool.deployment_deployed
        and standby_pool.ready_replicas >= active_cfg.standby.warm_replicas
        and len(standby_pool.active_traffic_pods) == 0
    )
    infrastructure_ok = bool(
        opa_ok
        and latest_bin_ok
        and primary_state.ready_replicas >= primary_state.spec_replicas
        and standby_ok
        and len(endpoints) >= 1
    )
    all_ready = bool(prom_ok and infrastructure_ok)
    if all_ready:
        notes = "All Stage 5 components and continuous 10-step (150m) Prometheus window verified ready."
    elif infrastructure_ok and prom_err:
        notes = (
            f"Pipeline, OPA, K8s, Standby, and active Prometheus latest bin ({latest_bin_scrapes}/60 scrapes) "
            f"are healthy; waiting for 10 consecutive 15m bins after pod restart ({prom_err})."
        )
    else:
        notes = f"Readiness check incomplete: {prom_err or 'inspect component statuses.'}"

    return ExperimentReadinessReport(
        checked_at_iso=_utc_now_iso(),
        ready_for_experiment=all_ready,
        prometheus_ok=prom_ok,
        prometheus_latest_bin_complete=latest_bin_ok,
        prometheus_latest_bin_scrapes=latest_bin_scrapes,
        window_start_iso=ctrl_rec.window_start_iso,
        window_end_iso=ctrl_rec.window_end_iso,
        prediction_target_iso=ctrl_rec.prediction_target_iso,
        min_scrape_count_observed=int(min_scrapes),
        latest_actual_cpu_util_percent=(latest_cpu if prom_err else ctrl_rec.last_observed_cpu_util_percent),
        predicted_cpu_util_percent=ctrl_rec.predicted_cpu_util_percent,
        opa_ok=opa_ok,
        opa_policy_status=ctrl_rec.opa_policy_status,
        primary_deployment_replicas=primary_state.spec_replicas,
        primary_deployment_ready=primary_state.ready_replicas,
        standby_deployment_replicas=standby_pool.spec_replicas,
        standby_deployment_ready=standby_pool.ready_replicas,
        standby_lifecycle_state=standby_pool.lifecycle_state,
        standby_traffic_isolated=(len(standby_pool.active_traffic_pods) == 0),
        service_endpoint_count=len(endpoints),
        target_cpu_util_percent=active_cfg.policy.target_cpu_util_percent,
        scale_up_threshold_percent=active_cfg.policy.scale_up_threshold_percent,
        scale_down_threshold_percent=active_cfg.policy.scale_down_threshold_percent,
        cooldown_seconds=active_cfg.policy.cooldown_seconds,
        min_replicas=active_cfg.policy.min_replicas,
        max_replicas=active_cfg.policy.max_replicas,
        notes=notes,
    )


def run_experiment_cycle(
    cfg: Optional[AutoscalerConfig] = None,
    dry_run: bool = True,
    end_ts: Optional[int] = None,
    state_path: Optional[Path] = None,
    events_csv_path: Optional[Path] = None,
    controller: Optional[PredictiveAutoscalerController] = None,
    autoscaler: Optional[CustomAutoscaler] = None,
    now_epoch: Optional[float] = None,
) -> Dict[str, Any]:
    """Execute one full Prometheus -> Prediction -> OPA -> Autoscaler -> Standby/K8s cycle."""
    active_cfg = cfg or AutoscalerConfig()
    if not dry_run and active_cfg.policy.dry_run:
        active_cfg = replace(active_cfg, policy=replace(active_cfg.policy, dry_run=False))

    ctrl = controller or PredictiveAutoscalerController(active_cfg)
    ascaler = autoscaler or CustomAutoscaler(active_cfg, dry_run=dry_run)

    state_file = state_path or (active_cfg.decision_log_dir / "experiment_state.json")
    csv_file = events_csv_path or (active_cfg.decision_log_dir / "experiment_150m_events.csv")
    latest_file = active_cfg.decision_log_dir / "experiment_150m_latest.json"

    last_scale_epoch: Optional[float] = None
    cycle_index = 1
    if state_file.exists():
        saved = json.loads(state_file.read_text(encoding="utf-8"))
        last_scale_epoch = saved.get("last_scale_epoch")
        cycle_index = int(saved.get("cycles_completed", 0)) + 1

    eval_epoch = time.time() if now_epoch is None else float(now_epoch)
    window = ctrl.fetcher.fetch_latest_window(end_ts=end_ts)
    primary_state = ascaler.actuator.get_deployment_status(
        active_cfg.prometheus.namespace,
        active_cfg.prometheus.deployment_name,
    )
    standby_pool = ascaler.standby_manager.get_standby_status()
    active_capacity = primary_state.spec_replicas + len(standby_pool.active_traffic_pods)

    decision_rec = ctrl.evaluate_window(
        window=window,
        current_replicas=active_capacity,
        now_epoch=eval_epoch,
        last_scale_epoch=last_scale_epoch,
    )
    exec_rec: AutoscalerExecutionRecord = ascaler.execute(decision_rec)

    if not exec_rec.dry_run and (exec_rec.actuation_executed or exec_rec.standby_executed):
        last_scale_epoch = eval_epoch

    row: Dict[str, Any] = {
        "cycle_index": cycle_index,
        "actual_cpu_util_percent": decision_rec.last_observed_cpu_util_percent,
        **asdict(exec_rec),
    }

    active_cfg.decision_log_dir.mkdir(parents=True, exist_ok=True)
    state_file.write_text(
        json.dumps(
            {
                "last_scale_epoch": last_scale_epoch,
                "cycles_completed": cycle_index,
                "updated_at_iso": _utc_now_iso(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    latest_file.write_text(json.dumps(row, indent=2), encoding="utf-8")

    row_df = pd.DataFrame([row])
    if csv_file.exists():
        prev_df = pd.read_csv(csv_file)
        row_df = pd.concat([prev_df, row_df], ignore_index=True)
    row_df.to_csv(csv_file, index=False)
    return row


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    parser = argparse.ArgumentParser(description="Stage 5 Experiment Runner & Readiness Verifier")
    parser.add_argument("--check-readiness", action="store_true", help="Verify readiness without mutating cluster")
    parser.add_argument("--once", action="store_true", help="Execute a single integrated control cycle")
    parser.add_argument("--cycles", type=int, default=10, help="Number of cycles for full experiment loop")
    parser.add_argument("--interval-sec", type=int, default=900, help="Seconds between experiment cycles")
    parser.add_argument("--live", action="store_true", help="Enable live Kubernetes actuation (default: dry-run)")
    parser.add_argument("--end-ts", type=int, default=None, help="Optional Unix timestamp override for Prometheus")
    args = parser.parse_args()

    cfg = AutoscalerConfig()
    if args.live:
        cfg = replace(cfg, policy=replace(cfg.policy, dry_run=False))

    if args.check_readiness or (not args.once and args.cycles <= 0):
        report = check_experiment_readiness(cfg)
        print(json.dumps(asdict(report), indent=2))
        return

    if args.once:
        res = run_experiment_cycle(cfg=cfg, dry_run=(not args.live), end_ts=args.end_ts)
        print(json.dumps(res, indent=2))
        return

    for idx in range(args.cycles):
        log.info("Starting experiment cycle %d/%d (dry_run=%s)", idx + 1, args.cycles, not args.live)
        run_experiment_cycle(cfg=cfg, dry_run=(not args.live))
        if idx < args.cycles - 1:
            time.sleep(args.interval_sec)


if __name__ == "__main__":
    main()
