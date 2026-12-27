"""Runtime orchestration for Continuous Rolling-Window Bitbrains BiLSTM CPU Prediction.

Reuses the verified `CPUPredictor`, `PromWindowFetcher`, and `prom_aggregation`
components without altering the trained model, scalers, or 6-feature 10-step contract.
Supports startup recovery from persisted Prometheus TSDB, strict gap rejection,
duplicate-window prevention, and continuous 15-minute rolling forecasting.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple
import urllib.error

from src.autoscaler.config import FEATURES_6, PredictorConfig, PrometheusConfig, ROOT_DIR
from src.autoscaler.predictor import CPUPredictor, ModelCompatibilityError, PredictionResult
from src.autoscaler.prom_aggregation import AggregatedBinResult, WindowValidationError
from src.autoscaler.prom_window_fetcher import PromWindowFetcher, TelemetryWindow


log = logging.getLogger("bilstm-prediction-service.runtime")

ARTIFACT_FILENAMES: Tuple[str, ...] = (
    "config.json",
    "model_checkpoint.pt",
    "scaler_x.joblib",
    "scaler_y.joblib",
)

TRANSPORT_ERRORS = (
    urllib.error.URLError,
    urllib.error.HTTPError,
    OSError,
    TimeoutError,
    subprocess.SubprocessError,
    json.JSONDecodeError,
)


def _utc_now_iso(epoch: Optional[float] = None) -> str:
    ts = time.time() if epoch is None else float(epoch)
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _ts_to_iso(ts: int) -> str:
    return datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def compute_artifact_hashes(model_dir: Path) -> Dict[str, str]:
    """Return SHA256 hex digests for each required Bitbrains BiLSTM artifact."""
    hashes: Dict[str, str] = {}
    for name in ARTIFACT_FILENAMES:
        fp = model_dir / name
        if fp.exists():
            h = hashlib.sha256()
            with fp.open("rb") as fh:
                for chunk in iter(lambda: fh.read(65536), b""):
                    h.update(chunk)
            hashes[name] = h.hexdigest().upper()
    return hashes


def load_config_from_env() -> Dict[str, Any]:
    """Build PredictorConfig, PrometheusConfig, and rolling runtime settings from env."""
    model_dir_raw = os.getenv("MODEL_DIR", "").strip()
    model_dir = Path(model_dir_raw) if model_dir_raw else (ROOT_DIR / "outputs" / "bitbrains_bilstm")

    prom_url = (
        os.getenv(
            "PROMETHEUS_URL",
            "http://prometheus.project-system.svc.cluster.local:9090",
        ).strip()
        or None
    )
    kubectl_prom = os.getenv("KUBECTL_PROM_SERVICE", "project-system/services/prometheus:9090").strip()

    prom_cfg = PrometheusConfig(
        namespace=os.getenv("TARGET_NAMESPACE", "lstm-experiments"),
        deployment_name=os.getenv("TARGET_DEPLOYMENT", "workload-primary"),
        container=os.getenv("TARGET_CONTAINER", "workload-engine"),
        active_pod_metric=os.getenv("ACTIVE_POD_METRIC", "workload_pod_active"),
        pod_regex=os.getenv("TARGET_POD_REGEX") or None,
        interval_sec=900,
        scrape_interval_sec=15,
        seq_length=10,
        min_scrapes_per_bin=int(os.getenv("MIN_SCRAPES_PER_BIN", "50")),
        expected_scrapes_per_bin=60,
        allow_incomplete_pod_exclusion=False,
        prometheus_url=prom_url,
        kubectl_prom_service=kubectl_prom,
        request_timeout_sec=float(os.getenv("PROMETHEUS_TIMEOUT_SEC", "10.0")),
    )
    pred_cfg = PredictorConfig(
        model_dir=model_dir,
        expected_features=FEATURES_6,
        target_feature="cpu_util_percent",
        seq_length=10,
        interval_sec=900,
        horizon_minutes=15,
    )
    return {
        "predictor_cfg": pred_cfg,
        "prom_cfg": prom_cfg,
        "max_history": max(1, int(os.getenv("PREDICTION_HISTORY_LIMIT", "200"))),
        "rolling_enabled": _env_bool("ROLLING_ENABLED", False),
        "rolling_poll_interval_sec": max(5.0, float(os.getenv("ROLLING_POLL_INTERVAL_SEC", "30.0"))),
        "auto_recover_on_startup": _env_bool("AUTO_RECOVER_ON_STARTUP", True),
        "recovery_lookback_bins": max(0, int(os.getenv("RECOVERY_LOOKBACK_BINS", "1"))),
        "persisted_search_hours": max(1, int(os.getenv("PERSISTED_SEARCH_HOURS", "72"))),
    }


@dataclass(frozen=True)
class PredictionRecord:
    """Serialized successful CPU prediction paired with validated input-window metadata."""

    status: str
    model_name: str
    model_tag: str
    predicted_cpu_util_percent: float
    last_observed_cpu_util_percent: float
    predicted_scaled_value: float
    horizon_minutes: int
    target_timestamp: str
    prediction_timestamp: str
    inference_latency_ms: float
    num_parameters: int
    input_window: Dict[str, Any]
    artifact_hashes: Dict[str, str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class PredictionCycleError(RuntimeError):
    """Structured error carrying readiness state and HTTP status code."""

    def __init__(self, state: str, message: str, http_status: int) -> None:
        super().__init__(message)
        self.state = state
        self.message = message
        self.http_status = http_status


class PredictionServiceRuntime:
    """Thread-safe rolling-window prediction service holding loaded BiLSTM model & bounded history."""

    def __init__(
        self,
        predictor_cfg: Optional[PredictorConfig] = None,
        prom_cfg: Optional[PrometheusConfig] = None,
        *,
        max_history: Optional[int] = None,
        rolling_enabled: Optional[bool] = None,
        rolling_poll_interval_sec: Optional[float] = None,
        auto_recover_on_startup: Optional[bool] = None,
        recovery_lookback_bins: Optional[int] = None,
        persisted_search_hours: Optional[int] = None,
        query_fn: Optional[Callable[[str, Dict[str, str]], Dict[str, Any]]] = None,
        time_fn: Optional[Callable[[], float]] = None,
    ) -> None:
        env = load_config_from_env()
        self.predictor_cfg = predictor_cfg or env["predictor_cfg"]
        self.prom_cfg = prom_cfg or env["prom_cfg"]
        self._time_fn = time_fn or time.time

        eff_max_hist = int(max_history if max_history is not None else env["max_history"])
        self.rolling_enabled = bool(env["rolling_enabled"] if rolling_enabled is None else rolling_enabled)
        self.rolling_poll_interval_sec = float(
            env["rolling_poll_interval_sec"]
            if rolling_poll_interval_sec is None
            else rolling_poll_interval_sec
        )
        self.auto_recover_on_startup = bool(
            env["auto_recover_on_startup"] if auto_recover_on_startup is None else auto_recover_on_startup
        )
        self.recovery_lookback_bins = int(
            env["recovery_lookback_bins"] if recovery_lookback_bins is None else recovery_lookback_bins
        )
        self.persisted_search_hours = int(
            env["persisted_search_hours"] if persisted_search_hours is None else persisted_search_hours
        )

        self.fetcher = PromWindowFetcher(self.prom_cfg, query_fn=query_fn)
        self.artifact_hashes: Dict[str, str] = compute_artifact_hashes(self.predictor_cfg.model_dir)
        self.predictor: Optional[CPUPredictor] = None
        self.model_load_error: Optional[str] = None
        self.model_name: str = "Bidirectional LSTM / BiLSTM (Bitbrains VM)"
        self.model_tag: str = "bitbrains_bilstm"

        try:
            self.predictor = CPUPredictor(self.predictor_cfg)
            self.model_tag = self.predictor.model_id
            self.model_name = str(self.predictor.model_cfg.get("model_label", self.model_name))
        except Exception as exc:
            self.model_load_error = f"{type(exc).__name__}: {exc}"

        self._lock = threading.Lock()
        self._run_lock = threading.Lock()
        self._history: Deque[PredictionRecord] = deque(maxlen=max(1, eff_max_hist))
        self._latest: Optional[PredictionRecord] = None
        self._last_predicted_window_end_ts: Optional[int] = None
        self._rolling_bins: Deque[AggregatedBinResult] = deque(maxlen=self.predictor_cfg.seq_length)
        self._recovered_from_persisted: bool = False
        self._known_gap_after_ts: Optional[int] = None

        # Rolling scheduler telemetry
        self._stop_event = threading.Event()
        self._rolling_thread: Optional[threading.Thread] = None
        self._last_poll_iso: Optional[str] = None
        self._rolling_cycles_executed: int = 0
        self._duplicate_windows_skipped: int = 0
        self._last_recovery_detail: Optional[str] = None

    @property
    def model_loaded(self) -> bool:
        return self.predictor is not None and self.model_load_error is None

    def health(self) -> Dict[str, Any]:
        """Return health payload for `/healthz`."""
        return {
            "status": "ok" if self.model_loaded else "error",
            "model_loaded": self.model_loaded,
            "model_tag": self.model_tag,
            "model_name": self.model_name,
            "model_load_error": self.model_load_error,
            "rolling_enabled": self.rolling_enabled,
            "rolling_thread_alive": bool(self._rolling_thread and self._rolling_thread.is_alive()),
            "artifact_hashes": dict(self.artifact_hashes),
        }

    def _check_prometheus_reachable(self) -> None:
        """Verify Prometheus HTTP API responds with status=='success'."""
        payload = self.fetcher._query_fn("query", {"query": "up"})
        if not isinstance(payload, dict) or payload.get("status") != "success":
            raise WindowValidationError(f"Prometheus health query returned unexpected payload: {payload}")

    @staticmethod
    def _classify_validation_state(
        messages: List[str],
        consecutive_valid: int,
        latest_bin_complete: bool,
        gap_detected: bool,
    ) -> str:
        combined = " | ".join(messages)
        incomplete_markers = (
            "Non-finite",
            "negative",
            "exceed 100",
            "Malformed",
            "Duplicate",
            "No samples returned",
            "Prometheus series missing",
        )
        if any(m in combined for m in incomplete_markers):
            return "TELEMETRY_INCOMPLETE"
        if gap_detected and not latest_bin_complete:
            return "TELEMETRY_INCOMPLETE"
        if latest_bin_complete and consecutive_valid < 10:
            return "WAITING_FOR_10_BINS"
        if consecutive_valid == 0 and "No active pods recorded" in combined:
            return "WAITING_FOR_10_BINS"
        if not latest_bin_complete:
            return "TELEMETRY_INCOMPLETE"
        return "WAITING_FOR_10_BINS"

    def probe_status(self, end_ts: Optional[int] = None) -> Dict[str, Any]:
        """Inspect model metadata, rolling readiness, latest prediction, and TSDB state."""
        now_sec = int(self._time_fn()) if end_ts is None else int(end_ts)
        aligned_end = (now_sec // self.prom_cfg.interval_sec) * self.prom_cfg.interval_sec
        next_boundary_ts = aligned_end + self.prom_cfg.interval_sec

        with self._lock:
            latest = self._latest
            last_pred_end_ts = self._last_predicted_window_end_ts
            rolling_bins = list(self._rolling_bins)
            recovered_persisted = self._recovered_from_persisted
            poll_iso = self._last_poll_iso
            cycles_exec = self._rolling_cycles_executed
            dup_skipped = self._duplicate_windows_skipped
            rec_detail = self._last_recovery_detail

        latest_summary = (
            {
                "predicted_cpu_util_percent": latest.predicted_cpu_util_percent,
                "last_observed_cpu_util_percent": latest.last_observed_cpu_util_percent,
                "prediction_timestamp": latest.prediction_timestamp,
                "target_timestamp": latest.target_timestamp,
                "window_start_iso": latest.input_window.get("window_start_iso"),
                "window_end_iso": latest.input_window.get("window_end_iso"),
                "inference_latency_ms": latest.inference_latency_ms,
                "model_tag": latest.model_tag,
            }
            if latest is not None
            else None
        )

        rolling_meta = {
            "enabled": self.rolling_enabled,
            "running": bool(self._rolling_thread and self._rolling_thread.is_alive()),
            "poll_interval_sec": self.rolling_poll_interval_sec,
            "last_poll_iso": poll_iso,
            "last_predicted_window_end_iso": _ts_to_iso(last_pred_end_ts) if last_pred_end_ts else None,
            "active_rolling_window_count": len(rolling_bins),
            "active_rolling_window_start_iso": _ts_to_iso(rolling_bins[0].timestamp) if rolling_bins else None,
            "active_rolling_window_end_iso": _ts_to_iso(rolling_bins[-1].timestamp) if rolling_bins else None,
            "active_rolling_window_isos": [_ts_to_iso(b.timestamp) for b in rolling_bins],
            "recovered_from_persisted_tsdb": recovered_persisted,
            "cycles_executed": cycles_exec,
            "duplicate_windows_skipped": dup_skipped,
            "last_recovery_detail": rec_detail,
        }

        base = {
            "model_name": self.model_name,
            "model_tag": self.model_tag,
            "checkpoint_loaded": self.model_loaded,
            "model_dir": str(self.predictor_cfg.model_dir),
            "artifact_hashes": dict(self.artifact_hashes),
            "feature_count": len(self.predictor_cfg.expected_features),
            "features": list(self.predictor_cfg.expected_features),
            "seq_length": self.predictor_cfg.seq_length,
            "sampling_interval_sec": self.predictor_cfg.interval_sec,
            "sampling_interval_minutes": self.predictor_cfg.interval_sec // 60,
            "historical_window_minutes": (self.predictor_cfg.seq_length * self.predictor_cfg.interval_sec) // 60,
            "forecast_horizon_minutes": self.predictor_cfg.horizon_minutes,
            "min_scrapes_per_bin": self.prom_cfg.min_scrapes_per_bin,
            "prometheus_url": self.prom_cfg.prometheus_url or f"kubectl://{self.prom_cfg.kubectl_prom_service}",
            "target_namespace": self.prom_cfg.namespace,
            "target_deployment": self.prom_cfg.deployment_name,
            "target_container": self.prom_cfg.container,
            "required_bins": self.prom_cfg.seq_length,
            "required_observations": self.prom_cfg.seq_length,
            "latest_prediction": latest_summary,
            "last_successful_prediction_status": "SUCCEEDED" if latest is not None else "NONE_YET",
            "rolling_scheduler": rolling_meta,
        }

        if not self.model_loaded:
            return {
                **base,
                "prometheus_available": False,
                "latest_telemetry_available": False,
                "complete_bins_available": 0,
                "valid_observations_available": 0,
                "latest_observation_timestamp": None,
                "waiting_for_new_telemetry": True,
                "next_expected_bin_iso": _ts_to_iso(next_boundary_ts),
                "gap_detected": False,
                "persisted_historical_window": None,
                "readiness_state": "MODEL_LOAD_ERROR",
                "detail": self.model_load_error or "Model artifacts failed to load.",
                "bin_statuses": [],
            }

        try:
            self._check_prometheus_reachable()
        except TRANSPORT_ERRORS as exc:
            return {
                **base,
                "prometheus_available": False,
                "latest_telemetry_available": False,
                "complete_bins_available": 0,
                "valid_observations_available": 0,
                "latest_observation_timestamp": None,
                "waiting_for_new_telemetry": True,
                "next_expected_bin_iso": _ts_to_iso(next_boundary_ts),
                "gap_detected": False,
                "persisted_historical_window": None,
                "readiness_state": "PROMETHEUS_UNAVAILABLE",
                "detail": f"Prometheus unreachable: {type(exc).__name__}: {exc}",
                "bin_statuses": [],
            }
        except WindowValidationError as exc:
            if "Prometheus API error" in str(exc) or "Prometheus health query" in str(exc):
                return {
                    **base,
                    "prometheus_available": False,
                    "latest_telemetry_available": False,
                    "complete_bins_available": 0,
                    "valid_observations_available": 0,
                    "latest_observation_timestamp": None,
                    "waiting_for_new_telemetry": True,
                    "next_expected_bin_iso": _ts_to_iso(next_boundary_ts),
                    "gap_detected": False,
                    "persisted_historical_window": None,
                    "readiness_state": "PROMETHEUS_UNAVAILABLE",
                    "detail": str(exc),
                    "bin_statuses": [],
                }

        try:
            probe = self.fetcher.probe_consecutive_window(
                end_ts=aligned_end,
                backtrack_bins=self.recovery_lookback_bins,
            )
        except TRANSPORT_ERRORS as exc:
            return {
                **base,
                "prometheus_available": False,
                "latest_telemetry_available": False,
                "complete_bins_available": 0,
                "valid_observations_available": 0,
                "latest_observation_timestamp": None,
                "waiting_for_new_telemetry": True,
                "next_expected_bin_iso": _ts_to_iso(next_boundary_ts),
                "gap_detected": False,
                "persisted_historical_window": None,
                "readiness_state": "PROMETHEUS_UNAVAILABLE",
                "detail": f"Prometheus transport error while probing rolling window: {exc}",
                "bin_statuses": [],
            }

        consec = int(probe["consecutive_valid_bins"])
        bin_statuses = list(probe["bin_statuses"])
        err_messages = list(probe["errors"])
        latest_obs_ts = probe["latest_observation_ts"]
        latest_obs_iso = _ts_to_iso(latest_obs_ts) if latest_obs_ts is not None else None
        latest_bin_complete = bool(bin_statuses and bin_statuses[-1]["complete"])
        window_anchor_ts = int(probe["window_anchor_ts"])
        gap_detected = bool(probe["gap_detected"])

        persisted_hist = None
        if consec == self.prom_cfg.seq_length:
            state = "READY"
            waiting_for_new = (last_pred_end_ts is not None and window_anchor_ts <= last_pred_end_ts)
            detail = (
                f"All {self.prom_cfg.seq_length}/{self.prom_cfg.seq_length} consecutive 15-minute bins "
                f"ending at {_ts_to_iso(window_anchor_ts)} meet completeness gate "
                f"(>={self.prom_cfg.min_scrapes_per_bin} scrapes/bin)."
            )
        else:
            state = self._classify_validation_state(
                err_messages, consec, latest_bin_complete, gap_detected
            )
            waiting_for_new = True
            last_err = err_messages[-1] if err_messages else "Insufficient consecutive bins."
            detail = (
                f"{consec}/{self.prom_cfg.seq_length} consecutive post-gap valid 15-minute observations available"
                + (" (gap detected in window; broken sequence rejected)" if gap_detected else "")
                + f"; {last_err}"
            )
            if recovered_persisted and len(rolling_bins) == self.prom_cfg.seq_length and latest is not None:
                persisted_hist = {
                    "available": True,
                    "window_end_ts": int(rolling_bins[-1].timestamp),
                    "window_start_iso": _ts_to_iso(int(rolling_bins[0].timestamp)),
                    "window_end_iso": _ts_to_iso(int(rolling_bins[-1].timestamp)),
                    "target_timestamp": latest.target_timestamp,
                }
            else:
                try:
                    persisted_hist = self.fetcher.find_latest_persisted_window(
                        end_ts=aligned_end,
                        lookback_hours=self.persisted_search_hours,
                    )
                except Exception:
                    persisted_hist = None

        next_expected_ts = (
            (last_pred_end_ts + self.prom_cfg.interval_sec)
            if (state == "READY" and last_pred_end_ts is not None and window_anchor_ts <= last_pred_end_ts)
            else next_boundary_ts
        )

        return {
            **base,
            "prometheus_available": True,
            "latest_telemetry_available": latest_bin_complete,
            "complete_bins_available": consec,
            "valid_observations_available": consec,
            "latest_observation_timestamp": latest_obs_iso,
            "latest_window_anchor_timestamp": _ts_to_iso(window_anchor_ts),
            "waiting_for_new_telemetry": waiting_for_new,
            "next_expected_bin_iso": _ts_to_iso(next_expected_ts),
            "gap_detected": gap_detected,
            "persisted_historical_window": persisted_hist,
            "readiness_state": state,
            "detail": detail,
            "bin_statuses": bin_statuses,
        }

    def run_prediction_cycle(
        self,
        end_ts: Optional[int] = None,
        *,
        force: bool = False,
        trigger_source: str = "api",
    ) -> Tuple[PredictionRecord, bool]:
        """Fetch validated 10x6 window from Prometheus, run BiLSTM, and store record.

        Returns `(record, duplicate_skipped)`. When `force=False` and `end_ts` resolves to
        the same `window_end_ts` that was already predicted, returns `(latest, True)`
        without re-running or duplicating history.
        """
        if not self.model_loaded or self.predictor is None:
            raise PredictionCycleError(
                "MODEL_LOAD_ERROR",
                self.model_load_error or "Model not loaded.",
                http_status=503,
            )

        with self._run_lock:
            now_sec = int(self._time_fn()) if end_ts is None else int(end_ts)
            aligned_end = (now_sec // self.prom_cfg.interval_sec) * self.prom_cfg.interval_sec

            # When `end_ts is None`, allow 1-bin backtrack ONLY if an unbroken 10-bin window exists
            # right behind the rollover boundary (never bridging gaps).
            chosen_end = aligned_end
            if end_ts is None and self.recovery_lookback_bins > 0:
                try:
                    probe = self.fetcher.probe_consecutive_window(
                        end_ts=aligned_end,
                        backtrack_bins=self.recovery_lookback_bins,
                    )
                    if int(probe["consecutive_valid_bins"]) == self.prom_cfg.seq_length:
                        chosen_end = int(probe["window_anchor_ts"])
                except TRANSPORT_ERRORS as exc:
                    raise PredictionCycleError(
                        "PROMETHEUS_UNAVAILABLE",
                        f"Prometheus unreachable: {type(exc).__name__}: {exc}",
                        http_status=503,
                    ) from exc

            with self._lock:
                existing = self._latest
                prev_end_ts = self._last_predicted_window_end_ts

            if not force and existing is not None and prev_end_ts == chosen_end:
                with self._lock:
                    self._duplicate_windows_skipped += 1
                return existing, True

            try:
                window: TelemetryWindow = self.fetcher.fetch_latest_window(end_ts=chosen_end)
            except TRANSPORT_ERRORS as exc:
                raise PredictionCycleError(
                    "PROMETHEUS_UNAVAILABLE",
                    f"Prometheus unreachable: {type(exc).__name__}: {exc}",
                    http_status=503,
                ) from exc
            except WindowValidationError as exc:
                msg = str(exc)
                if "Prometheus API error" in msg:
                    raise PredictionCycleError("PROMETHEUS_UNAVAILABLE", msg, http_status=503) from exc
                incomplete_markers = ("Non-finite", "negative", "exceed 100", "Malformed", "Duplicate")
                if any(m in msg for m in incomplete_markers):
                    raise PredictionCycleError("TELEMETRY_INCOMPLETE", msg, http_status=422) from exc
                status_snapshot = self.probe_status(end_ts=chosen_end)
                state = status_snapshot["readiness_state"]
                if state == "READY":
                    state = "TELEMETRY_INCOMPLETE"
                http_code = 503 if state == "PROMETHEUS_UNAVAILABLE" else 422
                raise PredictionCycleError(state, msg, http_status=http_code) from exc

    def _predict_and_record(
        self,
        window: TelemetryWindow,
        bins: Sequence[AggregatedBinResult],
        *,
        trigger_source: str,
        recovered_from_persisted: bool = False,
    ) -> PredictionRecord:
        """Run BiLSTM inference on a validated 10-bin window and update rolling state."""
        assert self.predictor is not None
        try:
            pred: PredictionResult = self.predictor.predict(window)
        except (ModelCompatibilityError, WindowValidationError) as exc:
            raise PredictionCycleError("TELEMETRY_INCOMPLETE", str(exc), http_status=422) from exc

        record = PredictionRecord(
            status="READY",
            model_name=self.model_name,
            model_tag=pred.model_id,
            predicted_cpu_util_percent=pred.predicted_cpu_util_percent,
            last_observed_cpu_util_percent=pred.last_observed_cpu_util_percent,
            predicted_scaled_value=pred.predicted_scaled_value,
            horizon_minutes=pred.horizon_minutes,
            target_timestamp=pred.target_iso,
            prediction_timestamp=_utc_now_iso(float(self._time_fn())),
            inference_latency_ms=pred.inference_latency_ms,
            num_parameters=pred.num_parameters,
            input_window={
                "shape": list(window.X.shape),
                "features": list(window.features),
                "seq_length": self.predictor_cfg.seq_length,
                "sampling_interval_sec": self.predictor_cfg.interval_sec,
                "window_minutes": (self.predictor_cfg.seq_length * self.predictor_cfg.interval_sec) // 60,
                "window_start_iso": window.window_start_iso,
                "window_end_iso": window.window_end_iso,
                "timestamps": [int(t) for t in window.timestamps.tolist()],
                "scrape_counts_per_step": window.scrape_counts_per_step,
                "namespace": window.namespace,
                "deployment_name": window.deployment_name,
                "container": window.container,
                "source": window.source,
                "trigger_source": trigger_source,
                "values": [[round(float(v), 6) for v in row] for row in window.X[0].tolist()],
            },
            artifact_hashes=dict(self.artifact_hashes),
        )

        window_end_ts = int(window.timestamps[-1])
        with self._lock:
            self._latest = record
            self._last_predicted_window_end_ts = window_end_ts
            self._rolling_bins = deque(bins, maxlen=self.predictor_cfg.seq_length)
            self._recovered_from_persisted = recovered_from_persisted
            self._history.appendleft(record)

        log.info(
            "Rolling prediction (%s): window=[%s..%s] -> predicted=%.4f%% (last_obs=%.4f%%) target=%s",
            trigger_source,
            window.window_start_iso,
            window.window_end_iso,
            record.predicted_cpu_util_percent,
            record.last_observed_cpu_util_percent,
            record.target_timestamp,
        )
        return record

    def run_prediction_cycle(
        self,
        end_ts: Optional[int] = None,
        *,
        force: bool = False,
        trigger_source: str = "api",
    ) -> Tuple[PredictionRecord, bool]:
        """Fetch validated 10x6 window from Prometheus, run BiLSTM, and store record.

        Returns `(record, duplicate_skipped)`. When `force=False` and `end_ts` resolves to
        the same `window_end_ts` that was already predicted, returns `(latest, True)`
        without re-running or duplicating history.
        """
        if not self.model_loaded or self.predictor is None:
            raise PredictionCycleError(
                "MODEL_LOAD_ERROR",
                self.model_load_error or "Model not loaded.",
                http_status=503,
            )

        with self._run_lock:
            now_sec = int(self._time_fn()) if end_ts is None else int(end_ts)
            aligned_end = (now_sec // self.prom_cfg.interval_sec) * self.prom_cfg.interval_sec

            chosen_end = aligned_end
            if end_ts is None and self.recovery_lookback_bins > 0:
                try:
                    probe = self.fetcher.probe_consecutive_window(
                        end_ts=aligned_end,
                        backtrack_bins=self.recovery_lookback_bins,
                    )
                    if int(probe["consecutive_valid_bins"]) == self.prom_cfg.seq_length:
                        chosen_end = int(probe["window_anchor_ts"])
                except TRANSPORT_ERRORS as exc:
                    raise PredictionCycleError(
                        "PROMETHEUS_UNAVAILABLE",
                        f"Prometheus unreachable: {type(exc).__name__}: {exc}",
                        http_status=503,
                    ) from exc

            with self._lock:
                existing = self._latest
                prev_end_ts = self._last_predicted_window_end_ts

            if not force and existing is not None and prev_end_ts == chosen_end:
                with self._lock:
                    self._duplicate_windows_skipped += 1
                return existing, True

            try:
                window, bins = self.fetcher.fetch_latest_window_with_bins(end_ts=chosen_end)
            except TRANSPORT_ERRORS as exc:
                raise PredictionCycleError(
                    "PROMETHEUS_UNAVAILABLE",
                    f"Prometheus unreachable: {type(exc).__name__}: {exc}",
                    http_status=503,
                ) from exc
            except WindowValidationError as exc:
                msg = str(exc)
                if "Prometheus API error" in msg:
                    raise PredictionCycleError("PROMETHEUS_UNAVAILABLE", msg, http_status=503) from exc
                incomplete_markers = ("Non-finite", "negative", "exceed 100", "Malformed", "Duplicate")
                if any(m in msg for m in incomplete_markers):
                    raise PredictionCycleError("TELEMETRY_INCOMPLETE", msg, http_status=422) from exc
                status_snapshot = self.probe_status(end_ts=chosen_end)
                state = status_snapshot["readiness_state"]
                if state == "READY":
                    state = "TELEMETRY_INCOMPLETE"
                http_code = 503 if state == "PROMETHEUS_UNAVAILABLE" else 422
                raise PredictionCycleError(state, msg, http_status=http_code) from exc

            record = self._predict_and_record(
                window,
                bins,
                trigger_source=trigger_source,
                recovered_from_persisted=False,
            )
            return record, False

    def step_rolling_once(self, end_ts: Optional[int] = None, *, source: str = "rolling_scheduler") -> Dict[str, Any]:
        """Advance the 10-bin rolling window on new contiguous bins or recover unbroken TSDB sequence."""
        if not self.model_loaded or self.predictor is None:
            return {"action": "MODEL_LOAD_ERROR", "detail": self.model_load_error}

        with self._run_lock:
            now_sec = int(self._time_fn()) if end_ts is None else int(end_ts)
            aligned_end = (now_sec // self.prom_cfg.interval_sec) * self.prom_cfg.interval_sec

            with self._lock:
                self._last_poll_iso = _utc_now_iso(float(now_sec))
                rolling_bins = list(self._rolling_bins)
                prev_end_ts = self._last_predicted_window_end_ts
                known_gap_after = self._known_gap_after_ts

            last_record: Optional[PredictionRecord] = None
            interval_sec = self.prom_cfg.interval_sec

            # 1. Explicit deque advancement when we already hold 10 consecutive observations
            if len(rolling_bins) == self.predictor_cfg.seq_length:
                anchor_ts = int(rolling_bins[-1].timestamp)
                next_ts = anchor_ts + interval_sec
                if next_ts > aligned_end:
                    with self._lock:
                        self._duplicate_windows_skipped += 1
                    return {
                        "action": "WAITING_FOR_NEW_BIN",
                        "duplicate_skipped": True,
                        "window_end_ts": anchor_ts,
                    }

                if known_gap_after != anchor_ts or source != "rolling_scheduler":
                    while next_ts <= aligned_end:
                        try:
                            new_bin = self.fetcher.fetch_single_bin(next_ts)
                        except TRANSPORT_ERRORS as exc:
                            return {"action": "PROMETHEUS_UNAVAILABLE", "detail": str(exc)}
                        except WindowValidationError:
                            if next_ts < aligned_end:
                                with self._lock:
                                    self._known_gap_after_ts = anchor_ts
                            break

                        # Remove oldest observation, append new observation, predict on updated 10-bin window
                        candidate_bins = rolling_bins[1:] + [new_bin]
                        try:
                            win = self.fetcher.build_window_from_bins(
                                candidate_bins,
                                source=f"rolling:end_ts={next_ts}",
                            )
                        except WindowValidationError:
                            break

                        last_record = self._predict_and_record(
                            win,
                            candidate_bins,
                            trigger_source=source,
                            recovered_from_persisted=False,
                        )
                        with self._lock:
                            self._rolling_cycles_executed += 1
                            self._known_gap_after_ts = None
                            prev_end_ts = next_ts
                        rolling_bins = candidate_bins
                        anchor_ts = next_ts
                        next_ts += interval_sec

                    if last_record is not None:
                        return {
                            "action": "PREDICTED",
                            "duplicate_skipped": False,
                            "record": last_record.to_dict(),
                        }

            # 2. If a gap prevented contiguous advancement (or cold start), inspect live trailing 10 bins
            try:
                probe = self.fetcher.probe_consecutive_window(
                    end_ts=aligned_end,
                    backtrack_bins=self.recovery_lookback_bins,
                )
            except Exception as exc:
                return {"action": "PROMETHEUS_UNAVAILABLE", "detail": str(exc)}

            consec = int(probe["consecutive_valid_bins"])
            target_anchor = int(probe["window_anchor_ts"])

            if consec == self.prom_cfg.seq_length:
                if prev_end_ts is not None and target_anchor <= prev_end_ts:
                    with self._lock:
                        self._duplicate_windows_skipped += 1
                    return {
                        "action": "WAITING_FOR_NEW_BIN",
                        "duplicate_skipped": True,
                        "window_end_ts": target_anchor,
                    }
                try:
                    win, bins = self.fetcher.fetch_latest_window_with_bins(end_ts=target_anchor)
                except TRANSPORT_ERRORS as exc:
                    return {"action": "PROMETHEUS_UNAVAILABLE", "detail": str(exc)}
                except WindowValidationError as exc:
                    return {"action": "TELEMETRY_INCOMPLETE", "detail": str(exc)}

                record = self._predict_and_record(
                    win,
                    bins,
                    trigger_source=source,
                    recovered_from_persisted=False,
                )
                with self._lock:
                    self._rolling_cycles_executed += 1
                    self._known_gap_after_ts = None
                return {
                    "action": "PREDICTED",
                    "duplicate_skipped": False,
                    "record": record.to_dict(),
                }

            # 3. Cold start or post-gap <10: search persisted TSDB for latest unbroken 10-bin window
            try:
                persisted = self.fetcher.find_latest_persisted_window(
                    end_ts=aligned_end,
                    lookback_hours=self.persisted_search_hours,
                    include_window_data=True,
                )
            except TRANSPORT_ERRORS as exc:
                return {"action": "PROMETHEUS_UNAVAILABLE", "detail": str(exc)}
            except Exception as exc:
                return {"action": "PROMETHEUS_UNAVAILABLE", "detail": str(exc)}

            if persisted is not None:
                p_end = int(persisted["window_end_ts"])
                if prev_end_ts is not None and p_end <= prev_end_ts:
                    with self._lock:
                        self._duplicate_windows_skipped += 1
                    return {
                        "action": "WAITING_FOR_NEW_BIN",
                        "duplicate_skipped": True,
                        "window_end_ts": prev_end_ts,
                        "post_gap_consecutive_bins": consec,
                    }

                p_win: TelemetryWindow = persisted["window"]
                p_bins: List[AggregatedBinResult] = persisted["bins"]
                is_historical = p_end < (aligned_end - self.recovery_lookback_bins * interval_sec)
                record = self._predict_and_record(
                    p_win,
                    p_bins,
                    trigger_source=source,
                    recovered_from_persisted=is_historical,
                )
                with self._lock:
                    self._rolling_cycles_executed += 1
                return {
                    "action": "PREDICTED",
                    "recovered_from_persisted_tsdb": is_historical,
                    "duplicate_skipped": False,
                    "record": record.to_dict(),
                }

            return {
                "action": "WAITING_FOR_TELEMETRY",
                "valid_observations_available": consec,
                "required_observations": self.prom_cfg.seq_length,
                "gap_detected": bool(probe["gap_detected"]),
            }

    def recover_on_startup(self, end_ts: Optional[int] = None) -> Dict[str, Any]:
        """Restore the latest valid consecutive 10-bin window from Prometheus TSDB regardless of age."""
        res = self.step_rolling_once(end_ts=end_ts, source="startup_recovery")
        detail = f"Startup recovery result: action={res.get('action')}"
        if res.get("action") == "PREDICTED":
            rec = res["record"]
            prefix = (
                "Restored 10 consecutive persisted historical observations"
                if res.get("recovered_from_persisted_tsdb")
                else "Restored 10 consecutive persisted observations"
            )
            detail = (
                f"{prefix} [{rec['input_window']['window_start_iso']}.."
                f"{rec['input_window']['window_end_iso']}] from Prometheus TSDB and generated immediate BiLSTM prediction "
                f"{rec['predicted_cpu_util_percent']}% -> {rec['target_timestamp']}."
            )
        elif res.get("action") == "WAITING_FOR_TELEMETRY":
            detail = (
                f"No unbroken 10-bin window found in persisted TSDB ({res.get('valid_observations_available', 0)}/10 "
                f"consecutive observations available); waiting without bridging gaps."
            )
        with self._lock:
            self._last_recovery_detail = detail
        log.info(detail)
        return res

    def start_rolling_loop(self) -> None:
        """Start daemon background loop polling Prometheus for new 15-minute bins."""
        if not self.rolling_enabled:
            return
        if self._rolling_thread is not None and self._rolling_thread.is_alive():
            return
        self._stop_event.clear()

        def _loop() -> None:
            if self.auto_recover_on_startup:
                try:
                    self.recover_on_startup()
                except Exception as exc:
                    log.warning("Startup recovery failed cleanly: %s", exc)
                self._stop_event.wait(self.rolling_poll_interval_sec)
            while not self._stop_event.is_set():
                try:
                    self.step_rolling_once(source="rolling_scheduler")
                except Exception as exc:
                    log.warning("Rolling scheduler tick failed cleanly: %s", exc)
                self._stop_event.wait(self.rolling_poll_interval_sec)

        self._rolling_thread = threading.Thread(target=_loop, daemon=True, name="bilstm-rolling-loop")
        self._rolling_thread.start()

    def stop_rolling_loop(self) -> None:
        """Stop background rolling loop cleanly."""
        self._stop_event.set()
        if self._rolling_thread is not None:
            self._rolling_thread.join(timeout=3.0)

    def get_latest(self) -> Dict[str, Any]:
        """Return latest real forecast, or explicit unavailable state without fabrication."""
        with self._lock:
            latest = self._latest
        if latest is not None:
            return {"available": True, **latest.to_dict()}

        status_snapshot = self.probe_status()
        return {
            "available": False,
            "status": status_snapshot["readiness_state"]
            if status_snapshot["readiness_state"] != "READY"
            else "NO_PREDICTION_YET",
            "model_name": self.model_name,
            "model_tag": self.model_tag,
            "complete_bins_available": status_snapshot["complete_bins_available"],
            "valid_observations_available": status_snapshot["valid_observations_available"],
            "required_bins": status_snapshot["required_bins"],
            "latest_observation_timestamp": status_snapshot["latest_observation_timestamp"],
            "waiting_for_new_telemetry": status_snapshot["waiting_for_new_telemetry"],
            "detail": (
                "Telemetry is ready; POST /api/prediction/run or wait for rolling tick to generate forecast."
                if status_snapshot["readiness_state"] == "READY"
                else status_snapshot["detail"]
            ),
            "prediction": None,
        }

    def get_history(self, limit: int = 50) -> Dict[str, Any]:
        """Return recent actual successful predictions (never fabricated)."""
        clamped = max(1, min(int(limit), 500))
        with self._lock:
            items = [r.to_dict() for r in list(self._history)[:clamped]]
        return {
            "model_tag": self.model_tag,
            "model_name": self.model_name,
            "count": len(items),
            "history": items,
        }
