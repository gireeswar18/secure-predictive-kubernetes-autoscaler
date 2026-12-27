"""In-cluster Predictive Autoscaler runtime connecting Prediction -> Policy -> OPA -> Custom Autoscaler."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hmac
import json
import logging
import math
import os
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple
import urllib.error
import urllib.request

from src.autoscaler.autoscaler import AutoscalerExecutionRecord, CustomAutoscaler
from src.autoscaler.config import (
    AutoscalerConfig,
    KubernetesConfig,
    OPAConfig,
    PredictorConfig,
    PrometheusConfig,
    ScalingPolicyConfig,
    StandbyConfig,
)
from src.autoscaler.controller import ControllerDecisionRecord
from src.autoscaler.k8s_actuator import KubectlAppsV1Actuator, KubernetesActuator
from src.autoscaler.opa_validator import OPAPolicyValidationResult, RegoOPAValidator
from src.autoscaler.predictor import PredictionResult
from src.autoscaler.scaling_policy import ScalingPolicyEngine, ScalingRecommendation
from src.autoscaler.standby_manager import KubectlStandbyPodManager, StandbyLifecycleManager
from src.autoscaler_service.k8s_incluster import InClusterK8sClient


log = logging.getLogger("predictive-autoscaler-service")


def _utc_now_iso(epoch: Optional[float] = None) -> str:
    ts = time.time() if epoch is None else float(epoch)
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_utc_iso(raw: Any) -> float:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"Missing or invalid UTC timestamp: {raw!r}")
    s = raw.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


class CycleConflictError(RuntimeError):
    """Raised when an overlapping evaluation cycle is attempted."""


class ModeAuthError(PermissionError):
    """Raised when operator authentication fails on mode switches."""


class ModeForbiddenError(PermissionError):
    """Raised when switching to live mode is disabled by Stage 4 guard."""


def load_autoscaler_service_config() -> Dict[str, Any]:
    """Load service runtime settings from environment variables."""
    dry_run_default = _env_bool("DRY_RUN", True)
    allow_live_mode = _env_bool("ALLOW_LIVE_MODE", False)
    if not allow_live_mode:
        dry_run_default = True

    cfg = AutoscalerConfig(
        prometheus=PrometheusConfig(
            namespace=os.getenv("TARGET_NAMESPACE", "lstm-experiments"),
            deployment_name=os.getenv("TARGET_DEPLOYMENT", "workload-primary"),
            container=os.getenv("TARGET_CONTAINER", "workload-engine"),
            prometheus_url=os.getenv(
                "PROMETHEUS_URL",
                "http://prometheus.project-system.svc.cluster.local:9090",
            ),
            kubectl_prom_service=os.getenv("KUBECTL_PROM_SERVICE", "project-system/services/prometheus:9090"),
        ),
        predictor=PredictorConfig(),
        policy=ScalingPolicyConfig(
            target_cpu_util_percent=float(os.getenv("TARGET_CPU_UTIL_PERCENT", "50.0")),
            min_replicas=int(os.getenv("MIN_REPLICAS", "1")),
            max_replicas=int(os.getenv("MAX_REPLICAS", "5")),
            scale_up_threshold_percent=float(os.getenv("SCALE_UP_THRESHOLD_PERCENT", "50.0")),
            scale_down_threshold_percent=float(os.getenv("SCALE_DOWN_THRESHOLD_PERCENT", "35.0")),
            cooldown_seconds=int(os.getenv("COOLDOWN_SECONDS", "900")),
            dry_run=dry_run_default,
        ),
        opa=OPAConfig(
            opa_server_url=os.getenv(
                "OPA_SERVER_URL",
                "http://opa-service.project-system.svc.cluster.local:8181/v1/data/autoscaler/policy/result",
            ),
            timeout_sec=float(os.getenv("OPA_TIMEOUT_SEC", "5.0")),
        ),
        kubernetes=KubernetesConfig(
            request_timeout_sec=float(os.getenv("K8S_TIMEOUT_SEC", "10.0")),
        ),
        standby=StandbyConfig(
            namespace=os.getenv("TARGET_NAMESPACE", "lstm-experiments"),
            standby_deployment_name=os.getenv("STANDBY_DEPLOYMENT", "standby-workload-primary"),
            service_name=os.getenv("TARGET_SERVICE", "workload-primary"),
            request_timeout_sec=float(os.getenv("K8S_TIMEOUT_SEC", "10.0")),
        ),
    )
    return {
        "autoscaler_cfg": cfg,
        "prediction_service_url": os.getenv(
            "PREDICTION_SERVICE_URL",
            "http://bilstm-prediction-service.project-system.svc.cluster.local:8004",
        ).rstrip("/"),
        "prediction_timeout_sec": float(os.getenv("PREDICTION_TIMEOUT_SEC", "10.0")),
        "prediction_max_age_sec": float(os.getenv("PREDICTION_MAX_AGE_SEC", "1200.0")),
        "prediction_target_grace_sec": float(os.getenv("PREDICTION_TARGET_GRACE_SEC", "300.0")),
        "dry_run": dry_run_default,
        "allow_live_mode": allow_live_mode,
        "auto_cycle_enabled": _env_bool("AUTO_CYCLE_ENABLED", False),
        "auto_cycle_interval_sec": float(os.getenv("AUTO_CYCLE_INTERVAL_SEC", "900.0")),
        "history_limit": max(1, int(os.getenv("AUTOSCALER_HISTORY_LIMIT", "200"))),
        "admin_token": os.getenv("AUTOSCALER_ADMIN_TOKEN", "").strip(),
    }


PredictionFetchFn = Callable[[str, float], Dict[str, Any]]
HttpHealthFn = Callable[[str, float], Tuple[bool, str]]


def _default_http_json_get(url: str, timeout_sec: float) -> Dict[str, Any]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _default_http_health(url: str, timeout_sec: float) -> Tuple[bool, str]:
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            return (200 <= resp.status < 300), f"HTTP {resp.status}"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


class AutoscalerServiceRuntime:
    """Thread-safe controller -> OPA -> CustomAutoscaler orchestration runtime."""

    def __init__(
        self,
        cfg: Optional[AutoscalerConfig] = None,
        *,
        prediction_service_url: Optional[str] = None,
        prediction_max_age_sec: Optional[float] = None,
        prediction_target_grace_sec: Optional[float] = None,
        dry_run: Optional[bool] = None,
        allow_live_mode: Optional[bool] = None,
        admin_token: Optional[str] = None,
        history_limit: Optional[int] = None,
        k8s_client: Optional[InClusterK8sClient] = None,
        actuator: Optional[KubernetesActuator] = None,
        standby_manager: Optional[StandbyLifecycleManager] = None,
        opa_validator: Optional[RegoOPAValidator] = None,
        prediction_fetch_fn: Optional[PredictionFetchFn] = None,
        http_health_fn: Optional[HttpHealthFn] = None,
        time_fn: Optional[Callable[[], float]] = None,
        last_scale_epoch: Optional[float] = None,
    ) -> None:
        env = load_autoscaler_service_config()
        self.cfg: AutoscalerConfig = cfg or env["autoscaler_cfg"]
        self.prediction_service_url = (prediction_service_url or env["prediction_service_url"]).rstrip("/")
        self.prediction_timeout_sec = float(env["prediction_timeout_sec"])
        self.prediction_max_age_sec = float(
            env["prediction_max_age_sec"] if prediction_max_age_sec is None else prediction_max_age_sec
        )
        self.prediction_target_grace_sec = float(
            env["prediction_target_grace_sec"] if prediction_target_grace_sec is None else prediction_target_grace_sec
        )
        self.allow_live_mode = bool(env["allow_live_mode"] if allow_live_mode is None else allow_live_mode)
        requested_dry = bool(env["dry_run"] if dry_run is None else dry_run)
        self.dry_run = True if not self.allow_live_mode else requested_dry
        if self.cfg.policy.dry_run != self.dry_run:
            self.cfg = replace(self.cfg, policy=replace(self.cfg.policy, dry_run=self.dry_run))

        self.admin_token = str(env["admin_token"] if admin_token is None else admin_token)
        self.auto_cycle_enabled = bool(env["auto_cycle_enabled"])
        self.auto_cycle_interval_sec = float(env["auto_cycle_interval_sec"])

        self.k8s_client = k8s_client or InClusterK8sClient(
            read_only=self.dry_run,
            allowed_namespaces=(self.cfg.prometheus.namespace,),
            allowed_scale_deployments=(
                self.cfg.prometheus.deployment_name,
                self.cfg.standby.standby_deployment_name,
            ),
            allowed_standby_pod_prefix=f"{self.cfg.standby.standby_deployment_name}-",
            traffic_label_key=self.cfg.standby.traffic_label_key,
            traffic_label_value=self.cfg.standby.traffic_label_value,
            state_label_key=self.cfg.standby.state_label_key,
        )
        self.actuator: KubernetesActuator = actuator or KubectlAppsV1Actuator(
            self.cfg.kubernetes, runner_fn=self.k8s_client.runner
        )
        self.standby_manager: StandbyLifecycleManager = standby_manager or KubectlStandbyPodManager(
            self.cfg.standby, runner_fn=self.k8s_client.runner
        )
        self.policy_engine = ScalingPolicyEngine(self.cfg.policy)
        self.opa_validator = opa_validator or RegoOPAValidator(self.cfg.opa, self.cfg.policy)
        self.autoscaler = CustomAutoscaler(
            cfg=self.cfg,
            actuator=self.actuator,
            standby_manager=self.standby_manager,
            dry_run=self.dry_run,
        )

        self._prediction_fetch_fn = prediction_fetch_fn or _default_http_json_get
        self._http_health_fn = http_health_fn or _default_http_health
        self._time_fn = time_fn or time.time

        self._cycle_lock = threading.Lock()
        self._state_lock = threading.Lock()
        max_hist = int(history_limit if history_limit is not None else env["history_limit"])
        self._history: Deque[Dict[str, Any]] = deque(maxlen=max(1, max_hist))
        self._latest: Optional[Dict[str, Any]] = None
        self._last_error: Optional[str] = None
        self._last_scale_epoch: Optional[float] = last_scale_epoch
        self._last_evaluated_prediction_key: Optional[str] = None
        self._duplicate_predictions_skipped: int = 0

    def _cooldown_state(self, now_epoch: float) -> Dict[str, Any]:
        with self._state_lock:
            last_ep = self._last_scale_epoch
        cd = int(self.cfg.policy.cooldown_seconds)
        if last_ep is None:
            return {
                "cooldown_seconds": cd,
                "last_scale_epoch": None,
                "last_scale_iso": None,
                "cooldown_active": False,
                "remaining_seconds": 0,
            }
        elapsed = max(0.0, now_epoch - last_ep)
        rem = max(0, int(math.ceil(cd - elapsed))) if elapsed < cd else 0
        return {
            "cooldown_seconds": cd,
            "last_scale_epoch": last_ep,
            "last_scale_iso": _utc_now_iso(last_ep),
            "cooldown_active": rem > 0,
            "remaining_seconds": rem,
        }

    def health(self) -> Dict[str, Any]:
        """Check prediction-service, OPA-service, and read-only Kubernetes API connectivity."""
        pred_ok, pred_detail = self._http_health_fn(f"{self.prediction_service_url}/healthz", 3.0)
        opa_base = (self.cfg.opa.opa_server_url or "").split("/v1/", 1)[0]
        if opa_base:
            opa_ok, opa_detail = self._http_health_fn(f"{opa_base}/health", 3.0)
        elif self.cfg.opa.opa_bin_path.exists() and self.cfg.opa.policy_path.exists():
            opa_ok, opa_detail = True, f"OPA CLI ready ({self.cfg.opa.policy_path.name})"
        else:
            opa_ok, opa_detail = False, "OPA URL and CLI policy not configured"
        k8s_probe = self.k8s_client.probe_readonly_resources(self.cfg.prometheus.namespace)
        all_ok = bool(pred_ok and opa_ok and k8s_probe.get("ok"))
        return {
            "status": "ok" if all_ok else "degraded",
            "mode": "DRY_RUN" if self.dry_run else "LIVE",
            "dry_run": self.dry_run,
            "allow_live_mode": self.allow_live_mode,
            "auto_cycle_enabled": self.auto_cycle_enabled,
            "dependencies": {
                "prediction_service": {"ok": pred_ok, "detail": pred_detail, "url": self.prediction_service_url},
                "opa_service": {"ok": opa_ok, "detail": opa_detail, "url": self.cfg.opa.opa_server_url},
                "kubernetes": k8s_probe,
            },
        }

    def _validate_prediction_payload(
        self, payload: Dict[str, Any], now_epoch: float
    ) -> Tuple[Optional[PredictionResult], Optional[str], Optional[str], Optional[str]]:
        """Validate prediction response cleanly; returns (PredictionResult, pred_ts_iso, pred_key, err)."""
        if not isinstance(payload, dict):
            return None, None, None, "Prediction payload is not a JSON object."
        if payload.get("available") is not True:
            detail = payload.get("detail") or payload.get("status") or "Prediction unavailable."
            return None, None, None, f"Prediction not available (status={payload.get('status')}): {detail}"
        if payload.get("status") != "READY":
            return None, None, None, f"Prediction status is '{payload.get('status')}', expected 'READY'."
        if payload.get("model_tag") != "bitbrains_bilstm":
            return None, None, None, f"Unexpected model_tag '{payload.get('model_tag')}', expected 'bitbrains_bilstm'."

        pred_cpu = payload.get("predicted_cpu_util_percent")
        last_cpu = payload.get("last_observed_cpu_util_percent")
        if (
            not isinstance(pred_cpu, (int, float))
            or isinstance(pred_cpu, bool)
            or not math.isfinite(float(pred_cpu))
            or float(pred_cpu) < 0.0
            or float(pred_cpu) > 100.0
        ):
            return None, None, None, f"Invalid predicted_cpu_util_percent: {pred_cpu!r}."
        if (
            not isinstance(last_cpu, (int, float))
            or isinstance(last_cpu, bool)
            or not math.isfinite(float(last_cpu))
            or float(last_cpu) < 0.0
            or float(last_cpu) > 100.0
        ):
            return None, None, None, f"Invalid last_observed_cpu_util_percent: {last_cpu!r}."

        horizon = payload.get("horizon_minutes", 15)
        if horizon != self.cfg.predictor.horizon_minutes:
            return None, None, None, f"Invalid horizon_minutes={horizon}, expected {self.cfg.predictor.horizon_minutes}."

        try:
            target_iso = str(payload.get("target_timestamp") or "")
            target_ep = _parse_utc_iso(target_iso)
            pred_iso = str(payload.get("prediction_timestamp") or "")
            pred_ep = _parse_utc_iso(pred_iso)
            win = payload.get("input_window") or {}
            win_start_iso = str(win.get("window_start_iso") or "")
            win_end_iso = str(win.get("window_end_iso") or "")
            _parse_utc_iso(win_start_iso)
            _parse_utc_iso(win_end_iso)
            ts_list = win.get("timestamps")
            if ts_list is not None:
                if not isinstance(ts_list, list) or len(ts_list) != self.cfg.predictor.seq_length:
                    raise ValueError(
                        f"Expected {self.cfg.predictor.seq_length} input_window timestamps, got {ts_list!r}"
                    )
                expected_diff = self.cfg.predictor.interval_sec
                for idx in range(len(ts_list) - 1):
                    if int(ts_list[idx + 1]) - int(ts_list[idx]) != expected_diff:
                        raise ValueError("Non-consecutive input_window timestamps.")
        except (ValueError, TypeError) as exc:
            return None, None, None, f"Invalid timestamp metadata in prediction: {exc}"

        if pred_ep > now_epoch + 60.0:
            return None, None, None, f"Prediction timestamp {pred_iso} is in the future relative to controller clock."

        age_sec = now_epoch - pred_ep
        if age_sec > self.prediction_max_age_sec:
            return (
                None,
                None,
                None,
                f"Stale prediction: age {age_sec:.0f}s exceeds max_age {self.prediction_max_age_sec:.0f}s "
                f"(prediction_timestamp={pred_iso}).",
            )

        if now_epoch > target_ep + self.prediction_target_grace_sec:
            return (
                None,
                None,
                None,
                f"Expired forecast horizon: target_timestamp {target_iso} passed more than "
                f"{self.prediction_target_grace_sec:.0f}s ago.",
            )

        pred = PredictionResult(
            model_id="bitbrains_bilstm",
            predicted_cpu_util_percent=float(pred_cpu),
            last_observed_cpu_util_percent=float(last_cpu),
            predicted_scaled_value=float(payload.get("predicted_scaled_value") or 0.0),
            horizon_minutes=int(horizon),
            window_start_iso=win_start_iso,
            window_end_iso=win_end_iso,
            target_iso=target_iso,
            inference_latency_ms=float(payload.get("inference_latency_ms") or 0.0),
            num_parameters=int(payload.get("num_parameters") or 0),
        )
        pred_key = f"{pred_iso}|{target_iso}|{win_end_iso}"
        return pred, pred_iso, pred_key, None

    @staticmethod
    def _classify_proposed_action(
        rec: ScalingRecommendation,
        exec_rec: AutoscalerExecutionRecord,
    ) -> Tuple[str, List[str]]:
        if exec_rec.opa_policy_status in ("OPA_DENY", "OPA_ERROR") or exec_rec.opa_allowed is not True:
            return "OPA_DENY", ["OPA_DENY"]

        actions: List[str] = []
        if exec_rec.standby_action in ("DRY_RUN_STANDBY_ACTIVATE", "STANDBY_ACTIVATE"):
            actions.append("STANDBY_ACTIVATION")
        elif exec_rec.standby_action in ("DRY_RUN_STANDBY_DEACTIVATE", "STANDBY_DEACTIVATE"):
            actions.append("STANDBY_DEACTIVATION")

        if exec_rec.execution_action in ("DRY_RUN_SCALE_UP", "SCALE_UP"):
            actions.append("DEPLOYMENT_SCALE_UP")
        elif exec_rec.execution_action in ("DRY_RUN_SCALE_DOWN", "SCALE_DOWN"):
            actions.append("DEPLOYMENT_SCALE_DOWN")

        if actions:
            return actions[0], actions

        if rec.decision in ("HOLD", "HOLD_COOLDOWN", "HOLD_GUARDRAIL"):
            return "HOLD", ["HOLD", "DRY_RUN_NOOP" if exec_rec.execution_action == "DRY_RUN_NOOP" else "NOOP"]

        return "DRY_RUN_NOOP", ["DRY_RUN_NOOP"]

    def _record_result(self, entry: Dict[str, Any], error_msg: Optional[str] = None) -> Dict[str, Any]:
        with self._state_lock:
            self._latest = entry
            self._history.appendleft(entry)
            self._last_error = error_msg
        return entry

    def run_cycle(self) -> Dict[str, Any]:
        """Run exactly one non-overlapping predictive autoscaling evaluation cycle."""
        if not self._cycle_lock.acquire(blocking=False):
            raise CycleConflictError("An autoscaling evaluation cycle is already in progress.")

        try:
            now_ep = float(self._time_fn())
            now_iso = _utc_now_iso(now_ep)
            effective_dry = bool(self.dry_run or not self.allow_live_mode)
            ns = self.cfg.prometheus.namespace
            dep = self.cfg.prometheus.deployment_name
            ctr = self.cfg.prometheus.container

            # 1. Fetch and validate real forecast from bilstm-prediction-service
            try:
                raw_pred = self._prediction_fetch_fn(
                    f"{self.prediction_service_url}/api/prediction/latest",
                    self.prediction_timeout_sec,
                )
            except Exception as exc:
                msg = f"Prediction service unavailable: {type(exc).__name__}: {exc}"
                log.warning("ts=%s | status=PREDICTION_UNAVAILABLE | %s", now_iso, msg)
                return self._record_result(
                    {
                        "evaluated_at_iso": now_iso,
                        "mode": "DRY_RUN" if effective_dry else "LIVE",
                        "dry_run": effective_dry,
                        "cycle_status": "PREDICTION_UNAVAILABLE",
                        "proposed_action": "PREDICTION_UNAVAILABLE",
                        "proposed_actions": ["PREDICTION_UNAVAILABLE"],
                        "standby_vs_deployment_note": "No evaluation performed because prediction service was unreachable.",
                        "prediction": None,
                        "kubernetes_before": None,
                        "recommendation": None,
                        "opa_result": None,
                        "autoscaler_result": None,
                        "cooldown_state": self._cooldown_state(now_ep),
                        "reason": msg,
                    },
                    error_msg=msg,
                )

            pred, pred_iso, pred_key, pred_err = self._validate_prediction_payload(raw_pred, now_ep)
            if pred is None or pred_err is not None:
                log.warning("ts=%s | status=PREDICTION_UNAVAILABLE | %s", now_iso, pred_err)
                return self._record_result(
                    {
                        "evaluated_at_iso": now_iso,
                        "mode": "DRY_RUN" if effective_dry else "LIVE",
                        "dry_run": effective_dry,
                        "cycle_status": "PREDICTION_UNAVAILABLE",
                        "proposed_action": "PREDICTION_UNAVAILABLE",
                        "proposed_actions": ["PREDICTION_UNAVAILABLE"],
                        "standby_vs_deployment_note": "No evaluation performed because forecast was missing, stale, or invalid.",
                        "prediction": {
                            "available": raw_pred.get("available") if isinstance(raw_pred, dict) else False,
                            "status": raw_pred.get("status") if isinstance(raw_pred, dict) else "INVALID",
                            "detail": pred_err,
                        },
                        "kubernetes_before": None,
                        "recommendation": None,
                        "opa_result": None,
                        "autoscaler_result": None,
                        "cooldown_state": self._cooldown_state(now_ep),
                        "reason": pred_err,
                    },
                    error_msg=pred_err,
                )

            with self._state_lock:
                already_done = (pred_key == self._last_evaluated_prediction_key)
                if already_done:
                    self._duplicate_predictions_skipped += 1

            if already_done:
                return {
                    "evaluated_at_iso": now_iso,
                    "mode": "DRY_RUN" if effective_dry else "LIVE",
                    "dry_run": effective_dry,
                    "duplicate_prediction_skipped": True,
                    "already_processed": True,
                    "cycle_status": "DUPLICATE_PREDICTION_SKIPPED",
                    "proposed_action": "DRY_RUN_NOOP",
                    "proposed_actions": ["DRY_RUN_NOOP"],
                    "standby_vs_deployment_note": "Forecast already processed once; waiting for next rolling prediction.",
                    "prediction": {**asdict(pred), "prediction_timestamp": pred_iso},
                    "kubernetes_before": None,
                    "recommendation": None,
                    "opa_result": None,
                    "autoscaler_result": None,
                    "cooldown_state": self._cooldown_state(now_ep),
                    "reason": f"Prediction '{pred_key}' already evaluated once; duplicate processing skipped.",
                }

            # 2. Read live Kubernetes workload state (read-only)
            try:
                primary_state = self.actuator.get_deployment_status(ns, dep)
                standby_state = self.standby_manager.get_standby_status()
                endpoints = (
                    self.actuator.get_service_endpoints(ns, self.cfg.standby.service_name)
                    if hasattr(self.actuator, "get_service_endpoints")
                    else []
                )
            except Exception as exc:
                msg = f"Failed reading live Kubernetes workload state: {exc}"
                log.error("ts=%s | status=K8S_READ_ERROR | %s", now_iso, msg)
                return self._record_result(
                    {
                        "evaluated_at_iso": now_iso,
                        "mode": "DRY_RUN" if effective_dry else "LIVE",
                        "dry_run": effective_dry,
                        "cycle_status": "K8S_READ_ERROR",
                        "proposed_action": "PREDICTION_UNAVAILABLE",
                        "proposed_actions": [],
                        "standby_vs_deployment_note": msg,
                        "prediction": {**asdict(pred), "prediction_timestamp": pred_iso},
                        "kubernetes_before": None,
                        "recommendation": None,
                        "opa_result": None,
                        "autoscaler_result": None,
                        "cooldown_state": self._cooldown_state(now_ep),
                        "reason": msg,
                    },
                    error_msg=msg,
                )

            active_standby_count = len(standby_state.active_traffic_pods)
            current_total_replicas = primary_state.spec_replicas + active_standby_count
            with self._state_lock:
                last_scale_ep = self._last_scale_epoch
                duplicate_forecast = (pred_key == self._last_evaluated_prediction_key)

            k8s_before = {
                "primary_deployment": asdict(primary_state),
                "standby_pool": {
                    "deployment": standby_state.standby_deployment,
                    "deployed": standby_state.deployment_deployed,
                    "spec_replicas": standby_state.spec_replicas,
                    "ready_replicas": standby_state.ready_replicas,
                    "available_replicas": standby_state.available_replicas,
                    "lifecycle_state": standby_state.lifecycle_state,
                    "active_traffic_pods": list(standby_state.active_traffic_pods),
                    "inactive_warm_pods": list(standby_state.inactive_warm_pods),
                },
                "service_endpoints": endpoints,
                "current_total_active_replicas": current_total_replicas,
            }

            # 3. Calculate scaling decision through existing ScalingPolicyEngine
            rec: ScalingRecommendation = self.policy_engine.recommend(
                predicted_cpu_util_percent=pred.predicted_cpu_util_percent,
                current_replicas=current_total_replicas,
                now_epoch=now_ep,
                last_scale_epoch=last_scale_ep,
            )

            # 4. Validate through external OPA HTTP service (fail-closed)
            opa_res: OPAPolicyValidationResult = self.opa_validator.validate(
                recommendation=rec,
                prediction=pred,
                namespace=ns,
                deployment_name=dep,
                now_epoch=now_ep,
                last_scale_epoch=last_scale_ep,
            )

            # 5. Build ControllerDecisionRecord and execute through existing CustomAutoscaler
            ctrl_rec = ControllerDecisionRecord(
                evaluated_at_iso=now_iso,
                dry_run=effective_dry,
                namespace=ns,
                deployment_name=dep,
                container=ctr,
                telemetry_source=f"prediction-service:{self.prediction_service_url}",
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
                standby_pod_status=standby_state.lifecycle_state,
                actuation_executed=False,
            )

            # Duplicate-prediction live-actuation guard: never re-actuate identical forecast in live mode
            ascaler = CustomAutoscaler(
                cfg=self.cfg,
                actuator=self.actuator,
                standby_manager=self.standby_manager,
                dry_run=True if (effective_dry or duplicate_forecast) else False,
            )
            exec_rec = ascaler.execute(ctrl_rec, opa_result=opa_res)

            with self._state_lock:
                self._last_evaluated_prediction_key = pred_key
                if exec_rec.actuation_executed or exec_rec.standby_executed:
                    self._last_scale_epoch = now_ep

            proposed_action, proposed_actions = self._classify_proposed_action(rec, exec_rec)
            if "STANDBY_ACTIVATION" in proposed_actions:
                distinction = (
                    "Promotes existing warm standby pod via label change (app=workload-primary, standby-state=active); "
                    + (
                        "plus primary Deployment scale-up for extra capacity."
                        if "DEPLOYMENT_SCALE_UP" in proposed_actions
                        else "primary Deployment replica count unchanged."
                    )
                )
            elif "STANDBY_DEACTIVATION" in proposed_actions:
                distinction = (
                    "Isolates promoted standby pod back to warm inactive pool via label removal; "
                    + (
                        "plus primary Deployment scale-down."
                        if "DEPLOYMENT_SCALE_DOWN" in proposed_actions
                        else "primary Deployment replica count unchanged."
                    )
                )
            elif "DEPLOYMENT_SCALE_UP" in proposed_actions or "DEPLOYMENT_SCALE_DOWN" in proposed_actions:
                distinction = "Changes primary Deployment replica count directly (standby pool unchanged)."
            elif proposed_action == "OPA_DENY":
                distinction = "Blocked by OPA fail-closed gate; zero standby promotion or Deployment scaling."
            else:
                distinction = "No replica or standby label change planned."

            entry = {
                "evaluated_at_iso": now_iso,
                "mode": "DRY_RUN" if effective_dry else "LIVE",
                "dry_run": exec_rec.dry_run,
                "duplicate_forecast_evaluated": duplicate_forecast,
                "cycle_status": exec_rec.execution_status,
                "proposed_action": proposed_action,
                "proposed_actions": proposed_actions,
                "standby_vs_deployment_note": distinction,
                "prediction": {
                    **asdict(pred),
                    "prediction_timestamp": pred_iso,
                },
                "kubernetes_before": k8s_before,
                "recommendation": asdict(rec),
                "opa_result": asdict(opa_res),
                "autoscaler_result": asdict(exec_rec),
                "cooldown_state": self._cooldown_state(now_ep),
                "reason": exec_rec.reason,
            }
            return self._record_result(entry, error_msg=None if opa_res.allowed else opa_res.reason)
        finally:
            self._cycle_lock.release()

    def set_mode(self, *, dry_run: bool, auth_token: Optional[str]) -> Dict[str, Any]:
        """Switch dry-run/live mode only when authenticated and explicitly allowed."""
        if not self.admin_token or not auth_token or not hmac.compare_digest(auth_token, self.admin_token):
            raise ModeAuthError("Unauthorized: missing or invalid operator bearer token.")
        if not dry_run and not self.allow_live_mode:
            raise ModeForbiddenError("Live scaling mode is disabled by runtime configuration (ALLOW_LIVE_MODE=false).")

        with self._state_lock:
            self.dry_run = bool(dry_run)
            self.cfg = replace(self.cfg, policy=replace(self.cfg.policy, dry_run=self.dry_run))
            self.autoscaler = CustomAutoscaler(
                cfg=self.cfg,
                actuator=self.actuator,
                standby_manager=self.standby_manager,
                dry_run=self.dry_run,
            )
            self.k8s_client.read_only = self.dry_run
        return {"dry_run": self.dry_run, "mode": "DRY_RUN" if self.dry_run else "LIVE"}

    def status(self) -> Dict[str, Any]:
        """Return current controller status, mode, latest decision, OPA/actuator state, and cooldown."""
        now_ep = float(self._time_fn())
        with self._state_lock:
            latest = self._latest
            last_err = self._last_error
            dup_skipped = self._duplicate_predictions_skipped
            last_pred_key = self._last_evaluated_prediction_key

        in_progress = self._cycle_lock.locked()
        pred = (latest or {}).get("prediction") or {}
        rec = (latest or {}).get("recommendation") or {}
        opa = (latest or {}).get("opa_result") or {}
        act = (latest or {}).get("autoscaler_result") or {}
        kb = (latest or {}).get("kubernetes_before") or {}

        ctrl_status = "CYCLE_IN_PROGRESS" if in_progress else (
            "WAITING_FOR_PREDICTION"
            if (latest and latest.get("cycle_status") == "PREDICTION_UNAVAILABLE")
            else ("READY" if latest else "IDLE")
        )
        return {
            "controller_status": ctrl_status,
            "mode": "DRY_RUN" if self.dry_run else "LIVE",
            "dry_run": self.dry_run,
            "allow_live_mode": self.allow_live_mode,
            "auto_cycle_enabled": self.auto_cycle_enabled,
            "cycle_in_progress": in_progress,
            "last_evaluation_timestamp": (latest or {}).get("evaluated_at_iso"),
            "last_prediction_timestamp": pred.get("prediction_timestamp"),
            "last_prediction_target_timestamp": pred.get("target_iso"),
            "last_predicted_cpu_util_percent": pred.get("predicted_cpu_util_percent"),
            "current_replicas": kb.get("current_total_active_replicas", rec.get("current_replicas")),
            "desired_replicas": rec.get("recommended_replicas"),
            "last_scaling_decision": rec.get("decision") or (latest or {}).get("cycle_status"),
            "last_proposed_action": (latest or {}).get("proposed_action"),
            "last_opa_result": opa or None,
            "last_actuator_result": (
                {
                    "execution_action": act.get("execution_action"),
                    "execution_status": act.get("execution_status"),
                    "actuation_executed": act.get("actuation_executed"),
                    "standby_action": act.get("standby_action"),
                    "standby_pod_status": act.get("standby_pod_status"),
                    "command_preview": act.get("command_preview"),
                    "standby_command_preview": act.get("standby_command_preview"),
                }
                if act
                else None
            ),
            "cooldown_state": self._cooldown_state(now_ep),
            "duplicate_predictions_skipped": dup_skipped,
            "last_evaluated_prediction_key": last_pred_key,
            "last_error": last_err,
        }

    def latest(self) -> Dict[str, Any]:
        with self._state_lock:
            latest = self._latest
        if latest is None:
            return {"available": False, "evaluation": None, "detail": "No evaluation cycle has run yet."}
        return {"available": True, **latest}

    def history(self, limit: int = 50) -> Dict[str, Any]:
        clamped = max(1, min(int(limit), 500))
        with self._state_lock:
            items = list(self._history)[:clamped]
        return {"count": len(items), "mode": "DRY_RUN" if self.dry_run else "LIVE", "history": items}
