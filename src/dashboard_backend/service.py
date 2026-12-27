"""Aggregated read-only observer & safe action proxy for the Control Dashboard."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import urllib.error
import urllib.parse
import urllib.request

from src.dashboard_backend.k8s_observer import ReadOnlyK8sObserver


HttpFn = Callable[[str, str, Optional[Dict[str, Any]], Optional[Dict[str, str]], float], Tuple[int, str]]


def _utc_iso(ts_epoch: Optional[float] = None) -> str:
    dt = (
        datetime.fromtimestamp(ts_epoch, tz=timezone.utc)
        if ts_epoch is not None
        else datetime.now(timezone.utc)
    )
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso(ts_iso: Optional[str]) -> Optional[float]:
    if not ts_iso:
        return None
    s = str(ts_iso).strip()
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        return datetime.fromisoformat(s).timestamp()
    except ValueError:
        return None


def _default_http(
    method: str,
    url: str,
    body: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout_sec: float = 4.0,
) -> Tuple[int, str]:
    payload = json.dumps(body).encode("utf-8") if body is not None else None
    req_headers = dict(headers or {})
    if payload is not None:
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=payload, method=method, headers=req_headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            return int(resp.status), resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        try:
            err_body = exc.read().decode("utf-8", errors="replace")
        finally:
            exc.close()
        return int(exc.code), err_body
    except Exception as exc:
        raise RuntimeError(f"{type(exc).__name__}: {exc}") from exc


@dataclass(frozen=True)
class ServiceEndpointsConfig:
    """Upstream service URLs supporting localhost tunnels or in-cluster Service DNS."""

    prometheus_url: str
    ddos_gateway_admin_url: str
    ddos_model_url: str
    traffic_generator_url: str
    prediction_service_url: str
    autoscaler_service_url: str
    opa_service_url: str
    k8s_exporter_url: str

    @classmethod
    def from_env(cls) -> "ServiceEndpointsConfig":
        use_pf = os.getenv("DASHBOARD_USE_PORT_FORWARD", "true").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        if use_pf:
            return cls(
                prometheus_url=os.getenv("PROMETHEUS_URL", "http://127.0.0.1:29090"),
                ddos_gateway_admin_url=os.getenv("DDOS_GATEWAY_ADMIN_URL", "http://127.0.0.1:28090"),
                ddos_model_url=os.getenv("DDOS_MODEL_URL", "http://127.0.0.1:28003"),
                traffic_generator_url=os.getenv("TRAFFIC_GENERATOR_URL", "http://127.0.0.1:28002"),
                prediction_service_url=os.getenv("PREDICTION_SERVICE_URL", "http://127.0.0.1:28004"),
                autoscaler_service_url=os.getenv("AUTOSCALER_SERVICE_URL", "http://127.0.0.1:28005"),
                opa_service_url=os.getenv("OPA_SERVICE_URL", "http://127.0.0.1:28181"),
                k8s_exporter_url=os.getenv("K8S_EXPORTER_URL", "http://127.0.0.1:29100"),
            )
        return cls(
            prometheus_url=os.getenv(
                "PROMETHEUS_URL", "http://prometheus.project-system.svc.cluster.local:9090"
            ),
            ddos_gateway_admin_url=os.getenv(
                "DDOS_GATEWAY_ADMIN_URL", "http://ddos-gateway-admin.project-system.svc.cluster.local:8090"
            ),
            ddos_model_url=os.getenv(
                "DDOS_MODEL_URL", "http://ddos-model-service.project-system.svc.cluster.local:8003"
            ),
            traffic_generator_url=os.getenv(
                "TRAFFIC_GENERATOR_URL", "http://traffic-generator.project-system.svc.cluster.local:8002"
            ),
            prediction_service_url=os.getenv(
                "PREDICTION_SERVICE_URL", "http://bilstm-prediction-service.project-system.svc.cluster.local:8004"
            ),
            autoscaler_service_url=os.getenv(
                "AUTOSCALER_SERVICE_URL", "http://predictive-autoscaler.project-system.svc.cluster.local:8005"
            ),
            opa_service_url=os.getenv(
                "OPA_SERVICE_URL", "http://opa-service.project-system.svc.cluster.local:8181"
            ),
            k8s_exporter_url=os.getenv(
                "K8S_EXPORTER_URL", "http://k8s-metrics-exporter.project-system.svc.cluster.local:9100"
            ),
        )


WORKLOAD_METRICS_6: tuple[tuple[str, str], ...] = (
    ("cpu_util_percent", "%"),
    ("mem_util_percent", "%"),
    ("net_in_bps", "B/s"),
    ("net_out_bps", "B/s"),
    ("disk_read_bytes_per_sec", "B/s"),
    ("disk_write_bytes_per_sec", "B/s"),
)

RANGE_OPTIONS: Dict[str, Tuple[int, int]] = {
    "30m": (1800, 15),
    "1h": (3600, 30),
    "3h": (10800, 60),
    "6h": (21600, 120),
    "24h": (86400, 300),
}


class DashboardAggregator:
    """Connects dashboard routes cleanly to live Kubernetes and project services."""

    def __init__(
        self,
        endpoints: Optional[ServiceEndpointsConfig] = None,
        k8s_observer: Optional[ReadOnlyK8sObserver] = None,
        http_fn: Optional[HttpFn] = None,
        time_fn: Optional[Callable[[], float]] = None,
    ) -> None:
        self.ep = endpoints or ServiceEndpointsConfig.from_env()
        self.k8s = k8s_observer or ReadOnlyK8sObserver()
        self._http = http_fn or _default_http
        self._time = time_fn or time.time
        self._last_good_pred: Optional[Tuple[float, Dict[str, Any]]] = None

    def _parallel_calls(self, tasks: Dict[str, Callable[[], Any]]) -> Dict[str, Any]:
        with ThreadPoolExecutor(max_workers=min(12, max(1, len(tasks)))) as pool:
            futs = {name: pool.submit(fn) for name, fn in tasks.items()}
            return {name: fut.result() for name, fut in futs.items()}

    def _get_json(self, base_url: str, path: str, timeout_sec: float = 5.0) -> Dict[str, Any]:
        url = f"{base_url.rstrip('/')}{path}"
        try:
            code, raw = self._http("GET", url, None, None, timeout_sec)
        except Exception as exc:
            return {"_ok": False, "_status": "UNAVAILABLE", "_http_code": None, "_error": str(exc)}
        try:
            parsed = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError as exc:
            return {
                "_ok": False,
                "_status": "DEGRADED",
                "_http_code": code,
                "_error": f"Invalid JSON response: {exc}",
            }
        if not (200 <= code < 300):
            return {
                "_ok": False,
                "_status": "DEGRADED",
                "_http_code": code,
                "_error": f"HTTP {code}",
                "data": parsed,
            }
        if isinstance(parsed, dict):
            return {"_ok": True, "_status": "HEALTHY", "_http_code": code, "_error": None, **parsed}
        return {"_ok": True, "_status": "HEALTHY", "_http_code": code, "_error": None, "data": parsed}

    def _get_text(self, base_url: str, path: str, timeout_sec: float = 5.0) -> Dict[str, Any]:
        url = f"{base_url.rstrip('/')}{path}"
        try:
            code, raw = self._http("GET", url, None, None, timeout_sec)
        except Exception as exc:
            return {"_ok": False, "_status": "UNAVAILABLE", "_http_code": None, "_error": str(exc), "text": ""}
        ok = 200 <= code < 300
        return {
            "_ok": ok,
            "_status": "HEALTHY" if ok else "DEGRADED",
            "_http_code": code,
            "_error": None if ok else f"HTTP {code}",
            "text": raw,
        }

    def _proxy_post(
        self,
        base_url: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
        timeout_sec: float = 12.0,
    ) -> Tuple[int, Dict[str, Any]]:
        url = f"{base_url.rstrip('/')}{path}"
        try:
            code, raw = self._http("POST", url, payload, headers, timeout_sec)
        except Exception as exc:
            return 503, {"ok": False, "status": "UNAVAILABLE", "error": str(exc)}
        try:
            parsed = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            parsed = {"raw": raw}
        if isinstance(parsed, dict):
            return code, {"ok": 200 <= code < 300, **parsed}
        return code, {"ok": 200 <= code < 300, "data": parsed}

    def _prom_instant(self, query: str) -> Dict[str, Any]:
        qs = urllib.parse.urlencode({"query": query})
        res = self._get_json(self.ep.prometheus_url, f"/api/v1/query?{qs}")
        if not res.get("_ok") or res.get("status") != "success":
            return {"available": False, "error": res.get("_error") or "Prometheus query failed", "result": []}
        return {"available": True, "error": None, "result": (res.get("data") or {}).get("result") or []}

    def _prom_range(self, query: str, start: float, end: float, step: int) -> Dict[str, Any]:
        qs = urllib.parse.urlencode(
            {"query": query, "start": f"{start:.0f}", "end": f"{end:.0f}", "step": f"{step}s"}
        )
        res = self._get_json(self.ep.prometheus_url, f"/api/v1/query_range?{qs}", timeout_sec=6.0)
        if not res.get("_ok") or res.get("status") != "success":
            return {"available": False, "error": res.get("_error") or "Prometheus range query failed", "result": []}
        return {"available": True, "error": None, "result": (res.get("data") or {}).get("result") or []}

    def get_health(self) -> Dict[str, Any]:
        now = self._time()
        res = self._parallel_calls(
            {
                "k8s_conn": self.k8s.cluster_connectivity,
                "prom_ready": lambda: self._get_text(self.ep.prometheus_url, "/-/ready"),
                "gw_health": lambda: self._get_json(self.ep.ddos_gateway_admin_url, "/healthz"),
                "model_health": lambda: self._get_json(self.ep.ddos_model_url, "/healthz"),
                "tg_health": lambda: self._get_json(self.ep.traffic_generator_url, "/healthz"),
                "pred_health": lambda: self._get_json(self.ep.prediction_service_url, "/healthz"),
                "auto_health": lambda: self._get_json(self.ep.autoscaler_service_url, "/healthz"),
                "opa_health": lambda: self._get_json(self.ep.opa_service_url, "/health"),
                "exp_health": lambda: self._get_json(self.ep.k8s_exporter_url, "/healthz"),
            }
        )
        k8s_conn = res["k8s_conn"]
        prom_ready = res["prom_ready"]
        gw_health = res["gw_health"]
        model_health = res["model_health"]
        tg_health = res["tg_health"]
        pred_health = res["pred_health"]
        auto_health = res["auto_health"]
        opa_health = res["opa_health"]
        exp_health = res["exp_health"]

        services = {
            "kubernetes": {
                "status": "HEALTHY" if k8s_conn["connected"] else "UNAVAILABLE",
                "connected": k8s_conn["connected"],
                "error": k8s_conn["error"],
                "namespaces": k8s_conn["namespaces"],
            },
            "prometheus": {"status": prom_ready["_status"], "error": prom_ready["_error"]},
            "ddos_gateway": {
                "status": (
                    "HEALTHY"
                    if gw_health.get("_ok") and gw_health.get("capture_running")
                    else ("DEGRADED" if gw_health.get("_ok") else gw_health["_status"])
                ),
                "capture_running": gw_health.get("capture_running"),
                "error": gw_health.get("_error"),
            },
            "ddos_model_service": {
                "status": model_health["_status"],
                "error": model_health.get("_error"),
            },
            "traffic_generator": {
                "status": tg_health["_status"],
                "error": tg_health.get("_error"),
            },
            "bilstm_prediction_service": {
                "status": (
                    "HEALTHY"
                    if pred_health.get("_ok") and pred_health.get("model_loaded")
                    else ("DEGRADED" if pred_health.get("_ok") else pred_health["_status"])
                ),
                "model_loaded": pred_health.get("model_loaded"),
                "rolling_thread_alive": pred_health.get("rolling_thread_alive"),
                "error": pred_health.get("_error"),
            },
            "predictive_autoscaler": {
                "status": auto_health["_status"],
                "mode": auto_health.get("mode"),
                "dry_run": auto_health.get("dry_run"),
                "auto_cycle_enabled": auto_health.get("auto_cycle_enabled"),
                "error": auto_health.get("_error"),
            },
            "opa_service": {"status": opa_health["_status"], "error": opa_health.get("_error")},
            "k8s_metrics_exporter": {
                "status": exp_health["_status"],
                "error": exp_health.get("_error"),
            },
        }
        statuses = [v["status"] for v in services.values()]
        if all(s == "HEALTHY" for s in statuses):
            overall = "HEALTHY"
        elif any(s == "UNAVAILABLE" for s in statuses):
            overall = "DEGRADED"
        else:
            overall = "DEGRADED"

        return {"checked_at_iso": _utc_iso(now), "overall_status": overall, "services": services}

    def _prediction_freshness(self, latest: Dict[str, Any], now: float) -> Dict[str, Any]:
        pred_ep = _parse_iso(latest.get("prediction_timestamp"))
        target_ep = _parse_iso(latest.get("target_timestamp"))
        age_sec = round(max(0.0, now - pred_ep), 1) if pred_ep is not None else None
        target_overdue_sec = round(now - target_ep, 1) if target_ep is not None else None
        is_fresh = bool(
            latest.get("available")
            and age_sec is not None
            and age_sec <= 1200.0
            and target_ep is not None
            and now <= target_ep + 300.0
        )
        stale_reason = None
        if not latest.get("available"):
            stale_reason = "No valid prediction"
        elif not is_fresh:
            if target_overdue_sec is not None and target_overdue_sec > 300.0:
                stale_reason = f"Recovered historical forecast (target timestamp passed {int(target_overdue_sec)}s ago)"
            else:
                stale_reason = "Forecast outside freshness window"
        return {
            "age_sec": age_sec,
            "max_age_sec": 1200.0,
            "target_grace_sec": 300.0,
            "is_fresh": is_fresh,
            "stale_reason": stale_reason,
        }

    def get_overview(self) -> Dict[str, Any]:
        now = self._time()
        res = self._parallel_calls(
            {
                "health": self.get_health,
                "workloads": lambda: self.k8s.get_namespace_workloads("lstm-experiments"),
                "pred_latest": lambda: self._get_json(self.ep.prediction_service_url, "/api/prediction/latest"),
                "pred_status": lambda: self._get_json(self.ep.prediction_service_url, "/api/prediction/status", timeout_sec=10.0),
                "auto_status": lambda: self._get_json(self.ep.autoscaler_service_url, "/api/autoscaler/status"),
                "gw_stats": lambda: self._get_json(self.ep.ddos_gateway_admin_url, "/api/stats"),
                "cpu_inst": lambda: self._prom_instant("cpu_util_percent"),
                "mem_inst": lambda: self._prom_instant("mem_util_percent"),
                "events": lambda: self.get_events(limit=8, include_logs=False),
            }
        )
        health = res["health"]
        workloads = res["workloads"]
        pred_latest = res["pred_latest"]
        pred_status = res["pred_status"]
        auto_status = res["auto_status"]
        gw_stats = res["gw_stats"]
        cpu_inst = res["cpu_inst"]
        mem_inst = res["mem_inst"]

        def _agg_instant(q_res: Dict[str, Any]) -> Tuple[Optional[float], Optional[str]]:
            if not q_res["available"] or not q_res["result"]:
                return None, None
            vals: List[float] = []
            ts_max: Optional[float] = None
            for item in q_res["result"]:
                pair = item.get("value") or []
                if len(pair) == 2:
                    try:
                        vals.append(float(pair[1]))
                        ts_max = max(ts_max or 0.0, float(pair[0]))
                    except (TypeError, ValueError):
                        pass
            if not vals:
                return None, None
            return round(sum(vals) / len(vals), 4), _utc_iso(ts_max)

        cur_cpu, cur_cpu_ts = _agg_instant(cpu_inst)
        cur_mem, cur_mem_ts = _agg_instant(mem_inst)

        pods = workloads.get("pods") or []
        active_app_pods = [p for p in pods if p["role"] in ("primary_active", "standby_promoted")]
        inactive_standby_pods = [p for p in pods if p["role"] == "standby_warm_inactive"]
        ready_pods = [p for p in pods if p["ready"]]
        k8s_current_replicas = self._extract_primary_deployment_replicas(workloads)
        current_replicas = auto_status.get("current_replicas")
        if current_replicas is None:
            current_replicas = k8s_current_replicas

        recent_events = res["events"]["events"]
        pred_freshness = self._prediction_freshness(pred_latest, now)

        return {
            "generated_at_iso": _utc_iso(now),
            "overall_status": health["overall_status"],
            "services": health["services"],
            "pod_summary": {
                "available": workloads.get("available", False),
                "error": workloads.get("error"),
                "active_application_pods": len(active_app_pods),
                "inactive_standby_pods": len(inactive_standby_pods),
                "ready_pods": len(ready_pods),
                "total_workload_pods": len(pods),
            },
            "telemetry": {
                "cpu_util_percent": cur_cpu,
                "cpu_timestamp_iso": cur_cpu_ts,
                "mem_util_percent": cur_mem,
                "mem_timestamp_iso": cur_mem_ts,
                "error": cpu_inst.get("error") or mem_inst.get("error"),
            },
            "prediction": {
                "available": pred_latest.get("available", False),
                "error": pred_latest.get("_error") or pred_status.get("_error"),
                "readiness_state": pred_status.get("readiness_state"),
                "predicted_cpu_util_percent": pred_latest.get("predicted_cpu_util_percent"),
                "last_observed_cpu_util_percent": pred_latest.get("last_observed_cpu_util_percent"),
                "prediction_timestamp": pred_latest.get("prediction_timestamp"),
                "target_timestamp": pred_latest.get("target_timestamp"),
                "freshness": pred_freshness,
            },
            "autoscaling": {
                "available": auto_status.get("_ok", False),
                "error": auto_status.get("_error"),
                "mode": auto_status.get("mode"),
                "dry_run": auto_status.get("dry_run"),
                "auto_cycle_enabled": auto_status.get("auto_cycle_enabled"),
                "decision": auto_status.get("last_scaling_decision"),
                "last_evaluation_timestamp": auto_status.get("last_evaluation_timestamp"),
                "opa_result": auto_status.get("last_opa_result"),
                "current_replicas": current_replicas,
                "desired_replicas": auto_status.get("desired_replicas"),
            },
            "security": {
                "available": gw_stats.get("_ok", False),
                "error": gw_stats.get("_error"),
                "flows_completed_total": ((gw_stats.get("flows") or {}).get("flows_completed_total")),
                "attack_total": ((gw_stats.get("model") or {}).get("attack_total")),
                "blocked_ips_count": ((gw_stats.get("mitigation") or {}).get("blocked_ips_count")),
            },
            "recent_events": recent_events,
        }

    def get_security(self) -> Dict[str, Any]:
        res = self._parallel_calls(
            {
                "gw_health": lambda: self._get_json(self.ep.ddos_gateway_admin_url, "/healthz"),
                "gw_stats": lambda: self._get_json(self.ep.ddos_gateway_admin_url, "/api/stats"),
                "gw_events": lambda: self._get_json(self.ep.ddos_gateway_admin_url, "/api/events?limit=100"),
                "flows_active": lambda: self._get_json(self.ep.ddos_gateway_admin_url, "/api/flows/active"),
                "flows_blocked": lambda: self._get_json(self.ep.ddos_gateway_admin_url, "/api/flows/blocked"),
                "model_health": lambda: self._get_json(self.ep.ddos_model_url, "/healthz"),
                "tg_status": lambda: self._get_json(self.ep.traffic_generator_url, "/api/traffic/status"),
                "sec_policies": self.k8s.get_security_policies,
            }
        )
        gw_health = res["gw_health"]
        gw_stats = res["gw_stats"]
        gw_events = res["gw_events"]
        flows_active = res["flows_active"]
        flows_blocked = res["flows_blocked"]
        model_health = res["model_health"]
        tg_status = res["tg_status"]
        sec_policies = res["sec_policies"]

        return {
            "generated_at_iso": _utc_iso(self._time()),
            "gateway_health": gw_health,
            "gateway_stats": gw_stats,
            "model_health": model_health,
            "traffic_generator": tg_status,
            "recent_events": gw_events.get("events") or [],
            "active_flows": flows_active.get("active_flows") or [],
            "blocked_flows": flows_blocked.get("blocked_flows") or [],
            "blocked_ips": flows_blocked.get("blocked_ips") or [],
            "attack_windows": flows_blocked.get("attack_windows") or {},
            "network_policies": sec_policies["network_policies"],
        }

    def get_monitoring(self, range_key: str = "3h") -> Dict[str, Any]:
        window_sec, step_sec = RANGE_OPTIONS.get(range_key, RANGE_OPTIONS["3h"])
        now = self._time()
        start = now - window_sec

        tasks: Dict[str, Callable[[], Any]] = {
            "targets_res": lambda: self._get_json(self.ep.prometheus_url, "/api/v1/targets?state=active"),
            "tsdb_res": lambda: self._get_json(self.ep.prometheus_url, "/api/v1/status/tsdb"),
            "pod_active_res": lambda: self._prom_instant("workload_pod_active"),
            "node_prom": lambda: self._prom_instant("node_cpu_seconds_total"),
            "node_top": self.k8s.get_node_metrics,
        }
        for metric_name, _unit in WORKLOAD_METRICS_6:
            tasks[f"inst:{metric_name}"] = lambda m=metric_name: self._prom_instant(m)
            tasks[f"rng:{metric_name}"] = lambda m=metric_name: self._prom_range(m, start, now, step_sec)

        res = self._parallel_calls(tasks)
        targets_res = res["targets_res"]
        tsdb_res = res["tsdb_res"]
        pod_active_res = res["pod_active_res"]
        node_prom = res["node_prom"]
        node_top = res["node_top"]

        metrics_data: Dict[str, Any] = {}
        latest_sample_epoch: Optional[float] = None

        for metric_name, unit in WORKLOAD_METRICS_6:
            inst = res[f"inst:{metric_name}"]
            rng = res[f"rng:{metric_name}"]

            per_pod_series: List[Dict[str, Any]] = []
            agg_buckets: Dict[int, List[float]] = {}

            for s in rng["result"]:
                metric_labels = s.get("metric") or {}
                pod_name = str(metric_labels.get("pod") or metric_labels.get("instance") or "unknown")
                pts: List[Dict[str, Any]] = []
                for pair in s.get("values") or []:
                    if len(pair) == 2:
                        try:
                            t_sec = int(float(pair[0]))
                            val = float(pair[1])
                        except (TypeError, ValueError):
                            continue
                        pts.append({"t": t_sec, "iso": _utc_iso(t_sec), "v": round(val, 4)})
                        agg_buckets.setdefault(t_sec, []).append(val)
                per_pod_series.append({"pod": pod_name, "points": pts})

            aggregate_points = [
                {
                    "t": t_sec,
                    "iso": _utc_iso(t_sec),
                    "v": round(sum(vals) / len(vals), 4),
                }
                for t_sec, vals in sorted(agg_buckets.items())
            ]

            per_pod_latest: Dict[str, Optional[float]] = {}
            metric_ts: Optional[float] = None
            for s in inst["result"]:
                pod_name = str((s.get("metric") or {}).get("pod") or "unknown")
                pair = s.get("value") or []
                if len(pair) == 2:
                    try:
                        t_sec = float(pair[0])
                        val = float(pair[1])
                        per_pod_latest[pod_name] = round(val, 4)
                        metric_ts = max(metric_ts or 0.0, t_sec)
                        latest_sample_epoch = max(latest_sample_epoch or 0.0, t_sec)
                    except (TypeError, ValueError):
                        pass

            agg_latest = (
                round(sum(v for v in per_pod_latest.values() if v is not None) / len(per_pod_latest), 4)
                if per_pod_latest
                else None
            )

            available = bool(rng["available"] and (per_pod_series or per_pod_latest))
            metrics_data[metric_name] = {
                "metric": metric_name,
                "unit": unit,
                "available": available,
                "error": rng["error"] or inst["error"] or (None if available else "No samples returned by Prometheus"),
                "aggregate_latest": agg_latest,
                "latest_timestamp_iso": _utc_iso(metric_ts) if metric_ts else None,
                "per_pod_latest": per_pod_latest,
                "per_pod_series": per_pod_series,
                "aggregate_series": aggregate_points,
            }

        active_targets = [
            {
                "job": (t.get("labels") or {}).get("job"),
                "pod": (t.get("discoveredLabels") or {}).get("__meta_kubernetes_pod_name"),
                "scrape_url": t.get("scrapeUrl"),
                "health": t.get("health"),
                "last_scrape": t.get("lastScrape"),
                "last_error": t.get("lastError"),
            }
            for t in ((targets_res.get("data") or {}).get("activeTargets") or [])
        ]

        return {
            "generated_at_iso": _utc_iso(now),
            "range": range_key if range_key in RANGE_OPTIONS else "3h",
            "step_sec": step_sec,
            "prometheus_available": targets_res.get("_ok", False),
            "prometheus_error": targets_res.get("_error"),
            "telemetry_latest_iso": _utc_iso(latest_sample_epoch) if latest_sample_epoch else None,
            "telemetry_age_sec": round(max(0.0, now - latest_sample_epoch), 1) if latest_sample_epoch else None,
            "active_pods_exporter_count": len(pod_active_res["result"]),
            "tsdb_head": (tsdb_res.get("data") or {}).get("headStats"),
            "targets": active_targets,
            "metrics": metrics_data,
            "node_prometheus_available": bool(node_prom["available"] and node_prom["result"]),
            "node_metrics_server": node_top,
        }

    def _build_input_window_monitor(
        self,
        status: Dict[str, Any],
        latest: Dict[str, Any],
        now: float,
    ) -> Dict[str, Any]:
        req_scrapes = int(status.get("min_scrapes_per_bin") or 50)
        req_bins = int(status.get("required_bins") or 10)
        completed_bins = int(status.get("complete_bins_available") or 0)
        raw_bins = status.get("bin_statuses") or []
        gap_detected = bool(status.get("gap_detected"))

        # Check whether any complete bin exists so earlier vs post-complete gaps are distinguished
        has_any_complete = any(bool(b.get("complete")) for b in raw_bins)
        first_complete_idx = next((i for i, b in enumerate(raw_bins) if b.get("complete")), None)

        slots: List[Dict[str, Any]] = []
        for idx, b in enumerate(raw_bins[:req_bins]):
            end_ts = b.get("timestamp")
            start_ts = (int(end_ts) - 900) if end_ts is not None else None
            end_iso = b.get("timestamp_iso") or (_utc_iso(int(end_ts)) if end_ts is not None else None)
            start_iso = _utc_iso(start_ts) if start_ts is not None else None
            err = b.get("error")
            complete = bool(b.get("complete"))

            scrapes = b.get("min_scrape_count_15m")
            if not complete and err:
                m = re.search(r"(\d+)\s+unique scrapes", str(err))
                if m:
                    scrapes = int(m.group(1))

            if complete:
                color = "GREEN"
                label = "COMPLETE"
                source_kind = "FRESH"
            elif err and "unique scrapes < required" in str(err):
                color = "RED"
                label = "INCOMPLETE"
                source_kind = "PARTIAL"
            elif has_any_complete and first_complete_idx is not None and idx > first_complete_idx:
                color = "RED"
                label = "GAP / MISSING"
                source_kind = "MISSING"
            else:
                color = "GREY"
                label = "NO DATA"
                source_kind = "NONE"

            slots.append(
                {
                    "bin_number": idx + 1,
                    "start_iso": start_iso,
                    "end_iso": end_iso,
                    "scrapes_received": int(scrapes) if scrapes is not None else 0,
                    "required_scrapes": req_scrapes,
                    "complete": complete,
                    "status_color": color,
                    "status_label": label,
                    "source_kind": source_kind,
                    "error": err,
                }
            )

        # Query Prometheus for the live currently-collecting open 15-minute bin
        anchor_iso = status.get("latest_window_anchor_timestamp")
        anchor_ep = _parse_iso(anchor_iso)
        current_bin: Optional[Dict[str, Any]] = None
        if anchor_ep is not None:
            cur_start = int(round(anchor_ep))
            cur_end = cur_start + 900
            elapsed = max(15, min(900, int(now - cur_start)))
            prom_cnt = self._prom_instant(
                f'count_over_time(cpu_util_percent{{namespace="lstm-experiments"}}[{elapsed}s])'
            )
            cur_scrapes: Optional[int] = None
            if prom_cnt["available"] and prom_cnt["result"]:
                try:
                    vals = [int(float((item.get("value") or [0, 0])[1])) for item in prom_cnt["result"]]
                    if vals:
                        cur_scrapes = min(vals)
                except (TypeError, ValueError):
                    cur_scrapes = None
            if cur_scrapes is None:
                cur_color, cur_label = ("GREY", "UNAVAILABLE")
            elif cur_scrapes >= req_scrapes:
                cur_color, cur_label = ("GREEN", "READY_FOR_BOUNDARY")
            elif cur_scrapes > 0:
                cur_color, cur_label = ("YELLOW", "COLLECTING")
            else:
                cur_color, cur_label = ("GREY", "NOT_STARTED")
            current_bin = {
                "start_iso": _utc_iso(cur_start),
                "end_iso": _utc_iso(cur_end),
                "scrapes_received": cur_scrapes,
                "required_scrapes": req_scrapes,
                "status_color": cur_color,
                "status_label": cur_label,
            }

        return {
            "readiness_state": status.get("readiness_state"),
            "completed_bins": completed_bins,
            "required_bins": req_bins,
            "required_scrapes": req_scrapes,
            "latest_observation_timestamp": status.get("latest_observation_timestamp"),
            "next_expected_bin_iso": status.get("next_expected_bin_iso"),
            "gap_detected": gap_detected,
            "current_collecting_bin": current_bin,
            "persisted_historical_window": status.get("persisted_historical_window"),
            "slots": slots,
        }

    def get_predictions(self) -> Dict[str, Any]:
        now = self._time()
        res = self._parallel_calls(
            {
                "health": lambda: self._get_json(self.ep.prediction_service_url, "/healthz", timeout_sec=8.0),
                "status": lambda: self._get_json(self.ep.prediction_service_url, "/api/prediction/status", timeout_sec=15.0),
                "latest": lambda: self._get_json(self.ep.prediction_service_url, "/api/prediction/latest", timeout_sec=10.0),
                "history": lambda: self._get_json(self.ep.prediction_service_url, "/api/prediction/history?limit=100", timeout_sec=10.0),
            }
        )
        health = res["health"]
        status = res["status"]
        latest = res["latest"]
        history = res["history"]

        if not status.get("_ok") and self._last_good_pred is not None:
            cached_ts, cached_payload = self._last_good_pred
            if (now - cached_ts) <= 60.0:
                return {
                    **cached_payload,
                    "generated_at_iso": _utc_iso(now),
                    "transient_warning": (
                        f"Prediction service busy at 15-minute boundary ({status.get('_error')}); "
                        f"displaying last verified snapshot from {_utc_iso(cached_ts)}."
                    ),
                }

        target_ep = _parse_iso(latest.get("target_timestamp"))
        freshness = self._prediction_freshness(latest, now)

        # Build chart points combining input window observed CPU & historical predictions
        hist_items = history.get("history") or []
        observed_vs_pred: List[Dict[str, Any]] = []
        latest_win = latest.get("input_window") or {}
        if latest.get("available") and latest_win.get("timestamps") and latest_win.get("values"):
            pred_by_target: Dict[int, float] = {}
            for h in hist_items:
                t_ep = _parse_iso(h.get("target_timestamp"))
                if t_ep is not None and isinstance(h.get("predicted_cpu_util_percent"), (int, float)):
                    pred_by_target[int(round(t_ep))] = float(h["predicted_cpu_util_percent"])
            for ts, row in zip(latest_win["timestamps"], latest_win["values"]):
                t_int = int(ts)
                observed_vs_pred.append(
                    {
                        "t": t_int,
                        "iso": _utc_iso(t_int),
                        "observed_cpu": round(float(row[0]), 4),
                        "predicted_cpu": round(pred_by_target[t_int], 4) if t_int in pred_by_target else None,
                    }
                )
            if target_ep is not None and isinstance(latest.get("predicted_cpu_util_percent"), (int, float)):
                observed_vs_pred.append(
                    {
                        "t": int(round(target_ep)),
                        "iso": latest.get("target_timestamp"),
                        "observed_cpu": None,
                        "predicted_cpu": round(float(latest["predicted_cpu_util_percent"]), 4),
                    }
                )

        payload = {
            "generated_at_iso": _utc_iso(now),
            "health": health,
            "status": status,
            "latest": latest,
            "freshness": freshness,
            "input_window_monitor": self._build_input_window_monitor(status, latest, now),
            "history": hist_items,
            "chart_series": observed_vs_pred,
            "transient_warning": None,
        }
        if status.get("_ok"):
            self._last_good_pred = (now, payload)
        return payload

    @staticmethod
    def _extract_primary_deployment_replicas(workloads: Dict[str, Any]) -> Optional[int]:
        if not isinstance(workloads, dict) or not workloads.get("available"):
            return None
        for dep in workloads.get("deployments") or []:
            if dep.get("name") == "workload-primary":
                val = dep.get("spec_replicas")
                if val is None:
                    val = dep.get("ready_replicas")
                return int(val) if val is not None else None
        return None

    def get_autoscaling(self) -> Dict[str, Any]:
        res = self._parallel_calls(
            {
                "health": lambda: self._get_json(self.ep.autoscaler_service_url, "/healthz"),
                "status": lambda: self._get_json(self.ep.autoscaler_service_url, "/api/autoscaler/status"),
                "latest": lambda: self._get_json(self.ep.autoscaler_service_url, "/api/autoscaler/latest"),
                "history": lambda: self._get_json(self.ep.autoscaler_service_url, "/api/autoscaler/history?limit=100"),
                "workloads": lambda: self.k8s.get_namespace_workloads("lstm-experiments"),
            }
        )
        health = res["health"]
        status = dict(res["status"] or {})
        latest = res["latest"]
        history = res["history"]
        k8s_current_replicas = self._extract_primary_deployment_replicas(res["workloads"])
        if status.get("current_replicas") is None and k8s_current_replicas is not None:
            status["current_replicas"] = k8s_current_replicas

        return {
            "generated_at_iso": _utc_iso(self._time()),
            "health": health,
            "status": status,
            "latest": latest,
            "k8s_current_replicas": k8s_current_replicas,
            "history": history.get("history") or [],
            "thresholds": {
                "scale_down_threshold_percent": 35.0,
                "target_cpu_util_percent": 50.0,
                "scale_up_threshold_percent": 50.0,
                "min_replicas": 1,
                "max_replicas": 5,
                "cooldown_seconds": (status.get("cooldown_state") or {}).get("cooldown_seconds", 900),
            },
        }

    def get_pods(self) -> Dict[str, Any]:
        res = self._parallel_calls(
            {
                "workloads": lambda: self.k8s.get_namespace_workloads("lstm-experiments"),
                "system_workloads": lambda: self.k8s.get_namespace_workloads("project-system"),
            }
        )
        workloads = res["workloads"]
        system_workloads = res["system_workloads"]
        return {
            "generated_at_iso": _utc_iso(self._time()),
            "lstm_experiments": workloads,
            "project_system": system_workloads,
            "standby_capabilities": {
                "standalone_promote_api": False,
                "standalone_deactivate_api": False,
                "reason": (
                    "Standby promotion and deactivation are orchestrated strictly inside OPA-approved "
                    "predictive autoscaler cycles (`POST /api/autoscaler/cycle`); no standalone standby API exists."
                ),
            },
        }

    def get_opa(self) -> Dict[str, Any]:
        res = self._parallel_calls(
            {
                "opa_health": lambda: self._get_json(self.ep.opa_service_url, "/health"),
                "opa_policies": lambda: self._get_json(self.ep.opa_service_url, "/v1/policies"),
                "auto_latest": lambda: self._get_json(self.ep.autoscaler_service_url, "/api/autoscaler/latest"),
                "auto_hist": lambda: self._get_json(self.ep.autoscaler_service_url, "/api/autoscaler/history?limit=50"),
                "sec": self.k8s.get_security_policies,
            }
        )
        opa_health = res["opa_health"]
        opa_policies = res["opa_policies"]
        auto_latest = res["auto_latest"]
        auto_hist = res["auto_hist"]
        sec = res["sec"]

        evaluations: List[Dict[str, Any]] = []
        for item in auto_hist.get("history") or []:
            opa_res = item.get("opa_result")
            if not opa_res:
                continue
            rec = item.get("recommendation") or {}
            act = item.get("autoscaler_result") or {}
            evaluations.append(
                {
                    "evaluated_at_iso": item.get("evaluated_at_iso"),
                    "mode": item.get("mode"),
                    "input_decision": rec.get("decision"),
                    "current_replicas": rec.get("current_replicas"),
                    "recommended_replicas": rec.get("recommended_replicas"),
                    "predicted_cpu_util_percent": rec.get("predicted_cpu_util_percent"),
                    "opa_decision": opa_res.get("decision"),
                    "opa_status": opa_res.get("status"),
                    "allowed": opa_res.get("allowed"),
                    "reason": opa_res.get("reason"),
                    "violations": opa_res.get("violations") or [],
                    "execution_action": act.get("execution_action"),
                    "actuation_executed": act.get("actuation_executed", False),
                }
            )

        return {
            "generated_at_iso": _utc_iso(self._time()),
            "opa_health": opa_health,
            "policies": opa_policies.get("result") or [],
            "policies_error": opa_policies.get("_error"),
            "latest_evaluation": evaluations[0] if evaluations else None,
            "evaluation_history": evaluations,
            "kubernetes_security": sec,
            "latest_autoscaler_cycle": auto_latest if auto_latest.get("available") else None,
        }

    def get_events(
        self,
        *,
        component: Optional[str] = None,
        event_type: Optional[str] = None,
        severity: Optional[str] = None,
        limit: int = 150,
        include_logs: bool = True,
    ) -> Dict[str, Any]:
        events: List[Dict[str, Any]] = []
        log_targets = (
            ("project-system", "ddos-gateway"),
            ("project-system", "ddos-model-service"),
            ("project-system", "bilstm-prediction-service"),
            ("project-system", "predictive-autoscaler"),
            ("lstm-experiments", "workload-primary"),
            ("lstm-experiments", "standby-workload-primary"),
        )
        tasks: Dict[str, Callable[[], Any]] = {
            "gw_ev": lambda: self._get_json(self.ep.ddos_gateway_admin_url, "/api/events?limit=100"),
            "pred_hist": lambda: self._get_json(self.ep.prediction_service_url, "/api/prediction/history?limit=50"),
            "auto_hist": lambda: self._get_json(self.ep.autoscaler_service_url, "/api/autoscaler/history?limit=50"),
            "k8s_ev": lambda: self.k8s.get_events(("lstm-experiments", "project-system")),
        }
        if include_logs:
            for ns, dep in log_targets:
                tasks[f"log:{ns}/{dep}"] = lambda n=ns, d=dep: self.k8s.get_recent_pod_logs(n, d, tail=15)

        res = self._parallel_calls(tasks)
        gw_ev = res["gw_ev"]
        for ev in gw_ev.get("events") or []:
            action = str(ev.get("mitigation_action") or "")
            label = str(ev.get("prediction") or "")
            sev = "WARNING" if ("BLOCK" in action or label == "DDOS ATTACK") else "INFO"
            events.append(
                {
                    "timestamp_iso": ev.get("timestamp_iso") or "",
                    "source": "ddos-gateway",
                    "component": "ddos-gateway",
                    "event_type": action or label or "FLOW_EVENT",
                    "severity": sev,
                    "description": (
                        f"Flow {ev.get('flow_id')} -> {label} (p={ev.get('attack_probability')}) "
                        f"| action={action}"
                    ),
                    "outcome": ev.get("flow_mitigation_action") or action,
                }
            )

        # 2. BiLSTM Prediction history
        pred_hist = res["pred_hist"]
        for p in pred_hist.get("history") or []:
            events.append(
                {
                    "timestamp_iso": p.get("prediction_timestamp") or "",
                    "source": "bilstm-prediction-service",
                    "component": "prediction-service",
                    "event_type": "PREDICTION_GENERATED",
                    "severity": "INFO",
                    "description": (
                        f"BiLSTM predicted CPU={p.get('predicted_cpu_util_percent')}% "
                        f"(last_obs={p.get('last_observed_cpu_util_percent')}%) -> target {p.get('target_timestamp')}"
                    ),
                    "outcome": p.get("status") or "READY",
                }
            )

        # 3. Autoscaler + OPA history
        auto_hist = res["auto_hist"]
        for h in auto_hist.get("history") or []:
            ts = h.get("evaluated_at_iso") or ""
            rec = h.get("recommendation") or {}
            opa = h.get("opa_result") or {}
            act = h.get("autoscaler_result") or {}
            cycle_status = str(h.get("cycle_status") or "")

            if cycle_status == "PREDICTION_UNAVAILABLE":
                events.append(
                    {
                        "timestamp_iso": ts,
                        "source": "predictive-autoscaler",
                        "component": "autoscaler",
                        "event_type": "PREDICTION_REJECTED",
                        "severity": "WARNING",
                        "description": str(h.get("reason") or "Prediction rejected"),
                        "outcome": cycle_status,
                    }
                )
                continue

            dec = str(rec.get("decision") or h.get("proposed_action") or "EVALUATED")
            events.append(
                {
                    "timestamp_iso": ts,
                    "source": "predictive-autoscaler",
                    "component": "autoscaler",
                    "event_type": f"AUTOSCALER_{dec}",
                    "severity": "WARNING" if cycle_status == "K8S_API_ERROR" else "INFO",
                    "description": (
                        f"{dec} ({rec.get('current_replicas')}->{rec.get('recommended_replicas')}) | "
                        f"mode={h.get('mode')} | action={act.get('execution_action')} | {h.get('reason')}"
                    ),
                    "outcome": cycle_status,
                }
            )
            if opa:
                opa_st = str(opa.get("status") or opa.get("decision") or "OPA")
                events.append(
                    {
                        "timestamp_iso": ts,
                        "source": "opa-service",
                        "component": "opa",
                        "event_type": opa_st,
                        "severity": "ERROR" if opa_st in ("OPA_DENY", "OPA_ERROR") else "INFO",
                        "description": str(opa.get("reason") or opa_st),
                        "outcome": opa_st,
                    }
                )

        # 4. Kubernetes native events
        events.extend(res["k8s_ev"])

        # Filter cleanly
        filtered = []
        comp_f = (component or "").strip().lower()
        type_f = (event_type or "").strip().lower()
        sev_f = (severity or "").strip().upper()
        for ev in events:
            if comp_f and comp_f not in str(ev.get("component") or "").lower():
                continue
            if type_f and type_f not in str(ev.get("event_type") or "").lower():
                continue
            if sev_f and str(ev.get("severity") or "").upper() != sev_f:
                continue
            filtered.append(ev)

        filtered.sort(key=lambda item: _parse_iso(item.get("timestamp_iso")) or 0.0, reverse=True)

        # Recent service logs (actual pod logs only)
        logs: Dict[str, Any] = {}
        if include_logs:
            for ns, dep in log_targets:
                lines, err = res[f"log:{ns}/{dep}"]
                logs[f"{ns}/{dep}"] = {"lines": lines, "error": err}

        return {
            "generated_at_iso": _utc_iso(self._time()),
            "total_count": len(filtered),
            "events": filtered[: max(1, min(int(limit), 500))],
            "logs": logs,
        }

    def get_controls(self) -> Dict[str, Any]:
        res = self._parallel_calls(
            {
                "health": self.get_health,
                "auto_status": lambda: self._get_json(self.ep.autoscaler_service_url, "/api/autoscaler/status"),
                "pred_status": lambda: self._get_json(self.ep.prediction_service_url, "/api/prediction/status", timeout_sec=10.0),
                "tg_status": lambda: self._get_json(self.ep.traffic_generator_url, "/api/traffic/status"),
                "gw_stats": lambda: self._get_json(self.ep.ddos_gateway_admin_url, "/api/stats"),
            }
        )
        health = res["health"]
        auto_status = res["auto_status"]
        pred_status = res["pred_status"]
        tg_status = res["tg_status"]
        gw_stats = res["gw_stats"]

        return {
            "generated_at_iso": _utc_iso(self._time()),
            "services": health["services"],
            "autoscaler": auto_status,
            "prediction": {
                "readiness_state": pred_status.get("readiness_state"),
                "rolling_scheduler": pred_status.get("rolling_scheduler"),
            },
            "traffic_generator": tg_status,
            "ddos_gateway": gw_stats,
            "supported_controls": {
                "trigger_autoscaler_cycle": bool(auto_status.get("_ok")),
                "switch_autoscaler_mode": bool(auto_status.get("_ok") and auto_status.get("allow_live_mode")),
                "trigger_prediction_run": bool(pred_status.get("_ok")),
                "start_stop_traffic": bool(tg_status.get("_ok")),
                "clear_ddos_blocks": bool(gw_stats.get("_ok")),
                "toggle_auto_cycle_env": False,
                "manual_standby_promote_deactivate": False,
                "manual_allowlist_override": False,
            },
        }

    # --- Safe Proxy Actions ---
    def action_autoscaler_cycle(self) -> Tuple[int, Dict[str, Any]]:
        return self._proxy_post(self.ep.autoscaler_service_url, "/api/autoscaler/cycle", {})

    def action_autoscaler_mode(self, dry_run: bool, authorization: Optional[str]) -> Tuple[int, Dict[str, Any]]:
        if not authorization:
            return 401, {"ok": False, "error": "Operator Authorization Bearer token is required."}
        return self._proxy_post(
            self.ep.autoscaler_service_url,
            "/api/autoscaler/mode",
            {"dry_run": bool(dry_run)},
            headers={"Authorization": authorization},
        )

    def action_prediction_run(self, force: bool = False) -> Tuple[int, Dict[str, Any]]:
        qs = "?force=true" if force else ""
        return self._proxy_post(self.ep.prediction_service_url, f"/api/prediction/run{qs}", {})

    def action_traffic_start(
        self,
        mode: str,
        rate_per_sec: float = 2.0,
        duration_sec: float = 15.0,
        flood_pps: int = 100,
    ) -> Tuple[int, Dict[str, Any]]:
        if mode not in {"benign", "malicious", "mixed"}:
            return 400, {"ok": False, "error": f"Unsupported mode '{mode}'."}
        # Defensive safety cap for dashboard-initiated tests
        safe_rate = max(0.5, min(float(rate_per_sec), 10.0))
        safe_dur = max(1.0, min(float(duration_sec), 60.0))
        safe_pps = max(100, min(int(flood_pps), 1000))
        return self._proxy_post(
            self.ep.traffic_generator_url,
            "/api/traffic/start",
            {
                "mode": mode,
                "rate_per_sec": safe_rate,
                "duration_sec": safe_dur,
                "flood_pps": safe_pps,
            },
        )

    def action_traffic_stop(self) -> Tuple[int, Dict[str, Any]]:
        return self._proxy_post(self.ep.traffic_generator_url, "/api/traffic/stop", {})

    def action_mitigation_unblock(self, src_ip: Optional[str] = None) -> Tuple[int, Dict[str, Any]]:
        if src_ip is not None and not re.match(r"^[0-9]{1,3}(\.[0-9]{1,3}){3}$", src_ip.strip()):
            return 400, {"ok": False, "error": f"Invalid IPv4 address '{src_ip}'."}
        body = {"src_ip": src_ip.strip()} if src_ip else {}
        return self._proxy_post(self.ep.ddos_gateway_admin_url, "/api/mitigation/unblock", body)
