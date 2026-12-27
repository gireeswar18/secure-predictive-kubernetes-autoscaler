"""Unit and integration tests for the Control Dashboard backend & frontend assets."""

from __future__ import annotations

import json
import subprocess
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from fastapi.testclient import TestClient

from src.dashboard_backend.app import FRONTEND_DIR, create_app
from src.dashboard_backend.k8s_observer import ReadOnlyK8sObserver, parse_cpu_millicores, parse_memory_mib
from src.dashboard_backend.service import DashboardAggregator, ServiceEndpointsConfig


def _mock_kubectl_ok(cmd: List[str], _timeout: float) -> subprocess.CompletedProcess[str]:
    args = list(cmd[1:])
    if args[:2] == ["get", "namespaces"]:
        payload = {
            "items": [
                {"metadata": {"name": "default"}},
                {"metadata": {"name": "project-system"}},
                {"metadata": {"name": "lstm-experiments"}},
            ]
        }
        return subprocess.CompletedProcess(cmd, 0, json.dumps(payload), "")

    if args[:2] == ["top", "pods"]:
        if "lstm-experiments" in args:
            out = "workload-primary-abc   278m   15Mi\nstandby-workload-primary-xyz   5m   8Mi\n"
            return subprocess.CompletedProcess(cmd, 0, out, "")
        return subprocess.CompletedProcess(cmd, 0, "ddos-gateway-1   22m   40Mi\n", "")

    if args[:2] == ["top", "nodes"]:
        return subprocess.CompletedProcess(cmd, 0, "minikube   450m   11%   2048Mi   25%\n", "")

    if args[:2] == ["get", "deployments"]:
        ns = "lstm-experiments" if "lstm-experiments" in args else "project-system"
        items = (
            [
                {
                    "metadata": {"name": "workload-primary", "namespace": ns, "labels": {}},
                    "spec": {
                        "replicas": 1,
                        "template": {
                            "spec": {
                                "containers": [
                                    {
                                        "image": "lstm-workload-generator:latest",
                                        "resources": {"requests": {"cpu": "500m"}, "limits": {"cpu": "1"}},
                                    }
                                ]
                            }
                        },
                    },
                    "status": {"readyReplicas": 1, "availableReplicas": 1, "updatedReplicas": 1},
                },
                {
                    "metadata": {"name": "standby-workload-primary", "namespace": ns, "labels": {}},
                    "spec": {
                        "replicas": 1,
                        "template": {
                            "spec": {
                                "containers": [
                                    {
                                        "image": "lstm-workload-generator:latest",
                                        "resources": {"requests": {"cpu": "500m"}, "limits": {"cpu": "1"}},
                                    }
                                ]
                            }
                        },
                    },
                    "status": {"readyReplicas": 1, "availableReplicas": 1, "updatedReplicas": 1},
                },
            ]
            if ns == "lstm-experiments"
            else []
        )
        return subprocess.CompletedProcess(cmd, 0, json.dumps({"items": items}), "")

    if args[:2] == ["get", "pods"]:
        ns = "lstm-experiments" if "lstm-experiments" in args else "project-system"
        items = (
            [
                {
                    "metadata": {
                        "name": "workload-primary-abc",
                        "namespace": ns,
                        "labels": {"app": "workload-primary"},
                        "creationTimestamp": "2026-12-17T01:00:00Z",
                    },
                    "spec": {"nodeName": "minikube", "containers": [{"resources": {}}]},
                    "status": {
                        "phase": "Running",
                        "podIP": "10.244.0.10",
                        "conditions": [{"type": "Ready", "status": "True"}],
                        "containerStatuses": [{"restartCount": 0}],
                    },
                },
                {
                    "metadata": {
                        "name": "standby-workload-primary-xyz",
                        "namespace": ns,
                        "labels": {
                            "standby-pool": "standby-workload-primary",
                            "standby-state": "inactive",
                        },
                        "creationTimestamp": "2026-12-17T01:00:00Z",
                    },
                    "spec": {"nodeName": "minikube", "containers": [{"resources": {}}]},
                    "status": {
                        "phase": "Running",
                        "podIP": "10.244.0.11",
                        "conditions": [{"type": "Ready", "status": "True"}],
                        "containerStatuses": [{"restartCount": 0}],
                    },
                },
            ]
            if ns == "lstm-experiments"
            else [
                {
                    "metadata": {
                        "name": "ddos-gateway-1",
                        "namespace": ns,
                        "labels": {"app": "ddos-gateway"},
                    },
                    "spec": {"nodeName": "minikube", "containers": [{"resources": {}}]},
                    "status": {
                        "phase": "Running",
                        "podIP": "10.244.0.20",
                        "conditions": [{"type": "Ready", "status": "True"}],
                        "containerStatuses": [{"restartCount": 0}],
                    },
                }
            ]
        )
        return subprocess.CompletedProcess(cmd, 0, json.dumps({"items": items}), "")

    if args[:2] == ["get", "services"]:
        items = [
            {
                "metadata": {"name": "workload-primary"},
                "spec": {"type": "ClusterIP", "clusterIP": "10.96.1.10", "selector": {"app": "workload-primary"}, "ports": [{"port": 8080}]},
            }
        ]
        return subprocess.CompletedProcess(cmd, 0, json.dumps({"items": items}), "")

    if args[:2] == ["get", "endpointslices"]:
        items = [
            {
                "metadata": {"labels": {"kubernetes.io/service-name": "workload-primary"}},
                "endpoints": [
                    {
                        "conditions": {"ready": True, "serving": True},
                        "targetRef": {"name": "workload-primary-abc"},
                        "addresses": ["10.244.0.10"],
                    }
                ],
            }
        ]
        return subprocess.CompletedProcess(cmd, 0, json.dumps({"items": items}), "")

    if args[:2] == ["get", "networkpolicies"]:
        items = [
            {
                "metadata": {"name": "workload-primary-ingress", "namespace": "lstm-experiments"},
                "spec": {"podSelector": {"matchLabels": {"app": "workload-primary"}}, "policyTypes": ["Ingress"], "ingress": []},
            }
        ]
        return subprocess.CompletedProcess(cmd, 0, json.dumps({"items": items}), "")

    if args[:2] == ["get", "validatingadmissionpolicies"]:
        items = [
            {
                "metadata": {"name": "restrict-standby-pod-labels"},
                "spec": {"failurePolicy": "Fail", "validations": [{"expression": "true"}]},
            }
        ]
        return subprocess.CompletedProcess(cmd, 0, json.dumps({"items": items}), "")

    if args[:2] == ["get", "roles"]:
        return subprocess.CompletedProcess(cmd, 0, json.dumps({"items": []}), "")

    if args[:2] == ["get", "events"]:
        return subprocess.CompletedProcess(cmd, 0, json.dumps({"items": []}), "")

    if args[0] == "logs":
        return subprocess.CompletedProcess(cmd, 0, "INFO sample pod log line\n", "")

    return subprocess.CompletedProcess(cmd, 1, "", f"Unhandled mock cmd: {args}")


class FakeUpstream:
    def __init__(self) -> None:
        self.calls: List[Tuple[str, str, Optional[Dict[str, Any]], Optional[Dict[str, str]]]] = []
        self.prometheus_down = False
        self.node_exporter_present = False

    def __call__(
        self,
        method: str,
        url: str,
        body: Optional[Dict[str, Any]],
        headers: Optional[Dict[str, str]],
        timeout_sec: float,
    ) -> Tuple[int, str]:
        self.calls.append((method, url, body, headers))
        parsed = urlparse(url)
        port = parsed.port
        path = parsed.path

        if port == 19090:  # Prometheus
            if self.prometheus_down:
                raise RuntimeError("ConnectionRefusedError: Prometheus offline")
            if path == "/-/ready":
                return 200, "Prometheus Server is Ready.\n"
            if path == "/api/v1/targets":
                return 200, json.dumps(
                    {
                        "status": "success",
                        "data": {
                            "activeTargets": [
                                {
                                    "labels": {"job": "kubernetes-pods"},
                                    "discoveredLabels": {"__meta_kubernetes_pod_name": "workload-primary-abc"},
                                    "scrapeUrl": "http://10.244.0.10:9100/metrics",
                                    "health": "up",
                                    "lastScrape": "2026-12-17T09:00:00Z",
                                    "lastError": "",
                                }
                            ]
                        },
                    }
                )
            if path == "/api/v1/status/tsdb":
                return 200, json.dumps({"status": "success", "data": {"headStats": {"numSeries": 22, "chunkCount": 44}}})
            if path == "/api/v1/query":
                if "node_cpu_seconds_total" in parsed.query and not self.node_exporter_present:
                    return 200, json.dumps({"status": "success", "data": {"result": []}})
                return 200, json.dumps(
                    {
                        "status": "success",
                        "data": {
                            "result": [
                                {
                                    "metric": {"pod": "workload-primary-abc"},
                                    "value": [1797498000, "26.5"],
                                }
                            ]
                        },
                    }
                )
            if path == "/api/v1/query_range":
                return 200, json.dumps(
                    {
                        "status": "success",
                        "data": {
                            "result": [
                                {
                                    "metric": {"pod": "workload-primary-abc"},
                                    "values": [[1797497100, "25.0"], [1797498000, "26.5"]],
                                }
                            ]
                        },
                    }
                )

        if port == 18090:  # Gateway admin
            if path == "/healthz":
                return 200, json.dumps({"status": "ok", "capture_running": True})
            if path == "/api/stats":
                return 200, json.dumps(
                    {
                        "capture": {"interface": "eth0", "packets_captured_total": 120},
                        "flows": {"flows_completed_total": 14},
                        "model": {"benign_total": 12, "attack_total": 2},
                        "mitigation": {"flow_blocks_total": 2, "source_ip_blocks_total": 0, "blocked_ips_count": 0},
                        "traffic": {"forwarded_requests_total": 50, "rejected_requests_total": 1},
                        "last_attack_probability": 0.12,
                    }
                )
            if path == "/api/events":
                return 200, json.dumps(
                    {
                        "events": [
                            {
                                "timestamp_iso": "2026-12-17T09:00:00Z",
                                "flow_id": "flow-1",
                                "src_ip": "10.244.0.99",
                                "src_port": 51234,
                                "dst_ip": "10.244.0.10",
                                "dst_port": 8080,
                                "protocol": "TCP",
                                "fwd_packets": 5,
                                "bwd_packets": 4,
                                "duration_us": 12000,
                                "prediction": "BENIGN",
                                "attack_probability": 0.12,
                                "mitigation_action": "ALLOW",
                                "flow_mitigation_action": "ALLOW_FLOW",
                                "source_ip_mitigation_action": "ALLOW_IP",
                                "features": {"Flow Duration": 12000},
                            }
                        ]
                    }
                )
            if path == "/api/flows/active":
                return 200, json.dumps({"active_flows": []})
            if path == "/api/flows/blocked":
                return 200, json.dumps({"blocked_flows": [], "blocked_ips": [], "attack_windows": {}})
            if path == "/api/mitigation/unblock":
                return 200, json.dumps({"cleared": True, "removed": body})

        if port == 18003:  # Model A
            return 200, json.dumps({"status": "ok", "model": {"feature_count": 14, "threshold": 0.5}})

        if port == 18002:  # Traffic generator
            if path == "/healthz":
                return 200, json.dumps({"status": "ok"})
            if path == "/api/traffic/status":
                return 200, json.dumps(
                    {
                        "running": False,
                        "mode": "idle",
                        "target_url": "http://ddos-gateway.project-system.svc.cluster.local:8080",
                        "requests_sent": 20,
                        "requests_ok": 20,
                        "requests_blocked": 0,
                        "errors": 0,
                    }
                )
            if path == "/api/traffic/start":
                return 200, json.dumps({"started": True, **dict(body or {})})
            if path == "/api/traffic/stop":
                return 200, json.dumps({"stopped": True})

        if port == 18004:  # BiLSTM Prediction Service
            if path == "/healthz":
                return 200, json.dumps({"status": "ok", "model_loaded": True, "rolling_thread_alive": True})
            if path == "/api/prediction/status":
                return 200, json.dumps(
                    {
                        "model_name": "BiLSTM",
                        "model_tag": "bitbrains_bilstm",
                        "checkpoint_loaded": True,
                        "readiness_state": "READY",
                        "complete_bins_available": 10,
                        "required_bins": 10,
                        "feature_count": 6,
                        "rolling_scheduler": {"enabled": True, "thread_alive": True, "poll_seconds": 30},
                        "bin_statuses": [],
                    }
                )
            if path == "/api/prediction/latest":
                return 200, json.dumps(
                    {
                        "available": True,
                        "status": "READY",
                        "predicted_cpu_util_percent": 26.2064,
                        "last_observed_cpu_util_percent": 25.1,
                        "prediction_timestamp": "2026-12-17T08:59:00Z",
                        "target_timestamp": "2026-12-17T09:14:00Z",
                        "horizon_minutes": 15,
                        "inference_latency_ms": 11.4,
                        "input_window": {
                            "timestamps": [1797497100, 1797498000],
                            "window_start_iso": "2026-12-17T06:30:00Z",
                            "window_end_iso": "2026-12-17T08:59:00Z",
                            "values": [[25.0, 20.0, 0, 0, 0, 0], [25.1, 20.1, 0, 0, 0, 0]],
                        },
                    }
                )
            if path == "/api/prediction/history":
                return 200, json.dumps(
                    {
                        "history": [
                            {
                                "prediction_timestamp": "2026-12-17T08:59:00Z",
                                "target_timestamp": "2026-12-17T09:14:00Z",
                                "last_observed_cpu_util_percent": 25.1,
                                "predicted_cpu_util_percent": 26.2064,
                                "inference_latency_ms": 11.4,
                                "status": "READY",
                            }
                        ]
                    }
                )
            if path == "/api/prediction/run":
                return 200, json.dumps({"status": "READY", "predicted_cpu_util_percent": 26.2064})

        if port == 18005:  # Predictive Autoscaler
            if path == "/healthz":
                return 200, json.dumps({"status": "ok", "mode": "DRY_RUN", "dry_run": True, "auto_cycle_enabled": False})
            if path == "/api/autoscaler/status":
                return 200, json.dumps(
                    {
                        "mode": "DRY_RUN",
                        "dry_run": True,
                        "auto_cycle_enabled": False,
                        "allow_live_mode": True,
                        "last_scaling_decision": "HOLD",
                        "last_evaluation_timestamp": "2026-12-17T08:59:30Z",
                        "last_opa_result": "OPA_ALLOW",
                        "current_replicas": 1,
                        "desired_replicas": 1,
                        "cooldown_state": {"active": False, "remaining_seconds": 0, "cooldown_seconds": 900},
                    }
                )
            if path in {"/api/autoscaler/latest", "/api/autoscaler/cycle"}:
                payload = {
                    "available": True,
                    "evaluated_at_iso": "2026-12-17T08:59:30Z",
                    "mode": "DRY_RUN",
                    "dry_run": True,
                    "cycle_status": "DRY_RUN_EVALUATED",
                    "proposed_action": "HOLD",
                    "reason": "Predicted CPU within HOLD range",
                    "kubernetes_before": {"active_pod_count": 1, "inactive_standby_count": 1},
                    "recommendation": {
                        "decision": "HOLD",
                        "current_replicas": 1,
                        "recommended_replicas": 1,
                        "predicted_cpu_util_percent": 26.2064,
                    },
                    "opa_result": {"decision": "ALLOW", "status": "OPA_ALLOW", "allowed": True, "reason": "Policy compliant"},
                    "autoscaler_result": {"execution_action": "DRY_RUN_ONLY", "actuation_executed": False, "standby_executed": False},
                    "cooldown_state": {"active": False, "remaining_seconds": 0},
                }
                return 200, json.dumps(payload)
            if path == "/api/autoscaler/history":
                _, item_raw = self("GET", "http://127.0.0.1:18005/api/autoscaler/latest", None, None, timeout_sec)
                return 200, json.dumps({"history": [json.loads(item_raw)]})
            if path == "/api/autoscaler/mode":
                if not headers or headers.get("Authorization") != "Bearer secret-op":
                    return 401, json.dumps({"detail": "Invalid token"})
                return 200, json.dumps({"dry_run": bool((body or {}).get("dry_run", True))})

        if port == 18181:  # OPA
            if path == "/health":
                return 200, json.dumps({})
            if path == "/v1/policies":
                return 200, json.dumps({"result": [{"id": "autoscaling.rego", "raw": "package autoscaling\ndefault allow := false"}]})

        if port == 19100:  # Metrics exporter
            return 200, json.dumps({"status": "ok"})

        return 404, json.dumps({"error": f"unhandled {url}"})


class DashboardTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.upstream = FakeUpstream()
        self.k8s = ReadOnlyK8sObserver(runner_fn=_mock_kubectl_ok)
        self.agg = DashboardAggregator(
            endpoints=ServiceEndpointsConfig(
                prometheus_url="http://127.0.0.1:19090",
                ddos_gateway_admin_url="http://127.0.0.1:18090",
                ddos_model_url="http://127.0.0.1:18003",
                traffic_generator_url="http://127.0.0.1:18002",
                prediction_service_url="http://127.0.0.1:18004",
                autoscaler_service_url="http://127.0.0.1:18005",
                opa_service_url="http://127.0.0.1:18181",
                k8s_exporter_url="http://127.0.0.1:19100",
            ),
            k8s_observer=self.k8s,
            http_fn=self.upstream,
            time_fn=lambda: 1797498010.0,
        )
        self.app = create_app(aggregator=self.agg, manage_tunnels=False)
        self.client = TestClient(self.app)

    def test_frontend_static_assets_and_pages_served(self) -> None:
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn("Predictive Autoscaling Control Dashboard", res.text)
        for asset in [
            "/static/styles.css",
            "/static/api.js",
            "/static/components.js",
            "/static/charts.js",
            "/static/main.js",
            "/static/pages/overview.js",
            "/static/pages/security.js",
            "/static/pages/monitoring.js",
            "/static/pages/predictions.js",
            "/static/pages/autoscaling.js",
            "/static/pages/controls.js",
            "/static/pages/traffic_cpu.js",
        ]:
            r = self.client.get(asset)
            self.assertEqual(r.status_code, 200, f"Missing frontend asset {asset}")
        index_html = (Path(FRONTEND_DIR) / "index.html").read_text(encoding="utf-8")
        self.assertIn('data-page="overview"', index_html)
        self.assertIn('data-page="security"', index_html)
        self.assertIn('data-page="monitoring"', index_html)
        self.assertIn('data-page="predictions"', index_html)
        self.assertIn('data-page="autoscaling"', index_html)
        self.assertIn('data-page="controls"', index_html)
        self.assertIn('data-page="traffic_cpu"', index_html)
        self.assertNotIn('data-page="opa"', index_html)
        self.assertNotIn('data-page="pods"', index_html)

        comp_js = (Path(FRONTEND_DIR) / "components.js").read_text(encoding="utf-8")
        self.assertIn("NOT EVALUATED", comp_js)
        self.assertIn("normalizeOpaStatus", comp_js)
        self.assertIn("summarizeApplicationPods", comp_js)

        tc_js = (Path(FRONTEND_DIR) / "pages" / "traffic_cpu.js").read_text(encoding="utf-8")
        self.assertIn("Number(tg.errors || 0) > 0", tc_js)
        self.assertIn("Last probe diagnostic:", tc_js)
        # Verify ERROR on errors>0 precedes RUNNING, and STOPPED precedes IDLE (no premature last_error ERROR)
        err_pos = tc_js.index("Number(tg.errors || 0) > 0")
        run_pos = tc_js.index("if (tg.running)")
        stop_pos = tc_js.index("if (tg.stopped_at_iso)")
        self.assertLess(err_pos, run_pos)
        self.assertLess(run_pos, stop_pos)

        pred_js = (Path(FRONTEND_DIR) / "pages" / "predictions.js").read_text(encoding="utf-8")
        self.assertIn("telemetry-countdown-banner", pred_js)
        self.assertIn("WAITING FOR TELEMETRY", pred_js)
        self.assertIn("remaining * 900", pred_js)
        self.assertIn("REMAINING", pred_js)
        self.assertNotIn("Bin End (UTC)", pred_js)
        self.assertIn("Bin End (IST)", pred_js)

        api_js = (Path(FRONTEND_DIR) / "api.js").read_text(encoding="utf-8")
        self.assertIn("Asia/Kolkata", api_js)
        self.assertIn("fmtIst", api_js)

    def test_read_only_kubectl_guardrails_block_secrets_and_mutations(self) -> None:
        ro = ReadOnlyK8sObserver(runner_fn=_mock_kubectl_ok)
        for forbidden in (
            ["apply", "-f", "x.yaml"],
            ["patch", "pod", "p1"],
            ["delete", "pod", "p1"],
            ["scale", "deployment/x", "--replicas=2"],
            ["get", "secrets", "-n", "project-system"],
            ["get", "serviceaccounts", "-A"],
        ):
            with self.assertRaises(PermissionError):
                ro._run_ro(forbidden)

        self.assertEqual(parse_cpu_millicores("278m"), 278.0)
        self.assertEqual(parse_cpu_millicores("1"), 1000.0)
        self.assertEqual(parse_memory_mib("512Mi"), 512.0)
        self.assertEqual(parse_memory_mib("1Gi"), 1024.0)

    def test_all_dashboard_get_routes_return_expected_schemas(self) -> None:
        health = self.client.get("/api/dashboard/health").json()
        self.assertEqual(health["overall_status"], "HEALTHY")

        overview = self.client.get("/api/dashboard/overview").json()
        self.assertEqual(overview["pod_summary"]["active_application_pods"], 1)
        self.assertEqual(overview["pod_summary"]["inactive_standby_pods"], 1)
        self.assertAlmostEqual(overview["prediction"]["predicted_cpu_util_percent"], 26.2064)
        self.assertEqual(overview["autoscaling"]["decision"], "HOLD")
        self.assertTrue(overview["autoscaling"]["dry_run"])

        sec = self.client.get("/api/dashboard/security").json()
        self.assertEqual(sec["gateway_stats"]["flows"]["flows_completed_total"], 14)
        self.assertEqual(len(sec["recent_events"]), 1)

        mon = self.client.get("/api/dashboard/monitoring?range=1h").json()
        self.assertTrue(mon["prometheus_available"])
        self.assertFalse(mon["node_prometheus_available"])
        self.assertIn("cpu_util_percent", mon["metrics"])
        self.assertTrue(mon["metrics"]["cpu_util_percent"]["available"])
        self.assertTrue(mon["node_metrics_server"]["available"])

        pred = self.client.get("/api/dashboard/predictions").json()
        self.assertEqual(pred["status"]["model_tag"], "bitbrains_bilstm")
        self.assertTrue(pred["freshness"]["is_fresh"])

        auto = self.client.get("/api/dashboard/autoscaling").json()
        self.assertEqual(auto["latest"]["opa_result"]["status"], "OPA_ALLOW")
        self.assertFalse(auto["latest"]["autoscaler_result"]["actuation_executed"])

        pods = self.client.get("/api/dashboard/pods").json()
        self.assertFalse(pods["standby_capabilities"]["standalone_promote_api"])
        self.assertFalse(pods["standby_capabilities"]["standalone_deactivate_api"])

        opa = self.client.get("/api/dashboard/opa").json()
        self.assertEqual(len(opa["policies"]), 1)
        self.assertEqual(opa["latest_evaluation"]["opa_status"], "OPA_ALLOW")

        ev = self.client.get("/api/dashboard/events?component=opa&severity=INFO").json()
        self.assertGreaterEqual(ev["total_count"], 1)
        self.assertIn("project-system/ddos-gateway", ev["logs"])

        ctrl = self.client.get("/api/dashboard/controls").json()
        self.assertFalse(ctrl["supported_controls"]["toggle_auto_cycle_env"])
        self.assertFalse(ctrl["supported_controls"]["manual_standby_promote_deactivate"])
        self.assertFalse(ctrl["supported_controls"]["manual_allowlist_override"])

    def test_unavailable_prometheus_fails_closed_without_fake_numbers(self) -> None:
        self.upstream.prometheus_down = True
        mon = self.client.get("/api/dashboard/monitoring?range=3h").json()
        self.assertFalse(mon["prometheus_available"])
        self.assertIsNone(mon["metrics"]["cpu_util_percent"]["aggregate_latest"])
        self.assertFalse(mon["metrics"]["cpu_util_percent"]["available"])

    def test_action_proxy_safety_and_validation(self) -> None:
        # Cycle proxy (DRY_RUN)
        r_cyc = self.client.post("/api/dashboard/actions/autoscaler/cycle")
        self.assertEqual(r_cyc.status_code, 200)
        self.assertFalse(r_cyc.json()["autoscaler_result"]["actuation_executed"])

        # Mode switch rejects missing Authorization header cleanly
        r_mode_401 = self.client.post("/api/dashboard/actions/autoscaler/mode", json={"dry_run": True})
        self.assertEqual(r_mode_401.status_code, 401)
        r_mode_ok = self.client.post(
            "/api/dashboard/actions/autoscaler/mode",
            json={"dry_run": True},
            headers={"Authorization": "Bearer secret-op"},
        )
        self.assertEqual(r_mode_ok.status_code, 200)

        # Prediction manual run
        r_pred = self.client.post("/api/dashboard/actions/prediction/run")
        self.assertEqual(r_pred.status_code, 200)

        # Traffic validation & clamping
        r_bad = self.client.post("/api/dashboard/actions/traffic/start", json={"mode": "invalid"})
        self.assertEqual(r_bad.status_code, 400)
        r_ok = self.client.post(
            "/api/dashboard/actions/traffic/start",
            json={"mode": "benign", "rate_per_sec": 999.0, "duration_sec": 999.0, "flood_pps": 99999},
        )
        self.assertEqual(r_ok.status_code, 200)
        self.assertEqual(r_ok.json()["rate_per_sec"], 10.0)
        self.assertEqual(r_ok.json()["duration_sec"], 60.0)
        self.assertEqual(r_ok.json()["flood_pps"], 1000)

        r_stop = self.client.post("/api/dashboard/actions/traffic/stop")
        self.assertEqual(r_stop.status_code, 200)

        # Mitigation unblock validation
        r_bad_ip = self.client.post("/api/dashboard/actions/mitigation/unblock", json={"src_ip": "not-an-ip"})
        self.assertEqual(r_bad_ip.status_code, 400)
        r_clr = self.client.post("/api/dashboard/actions/mitigation/unblock", json={"src_ip": "10.244.0.99"})
        self.assertEqual(r_clr.status_code, 200)

    def test_frontend_abort_has_explicit_reason_and_tunnel_fallback(self) -> None:
        from src.dashboard_backend.tunnel import _resolve_local_port
        import socket

        # Bind a socket on localhost so _resolve_local_port sees it busy and falls back cleanly
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            busy_port = int(s.getsockname()[1])
            alt_port = _resolve_local_port(busy_port)
            self.assertNotEqual(alt_port, busy_port)
            self.assertGreater(alt_port, 0)

        api_js = (Path(FRONTEND_DIR) / "api.js").read_text(encoding="utf-8")
        main_js = (Path(FRONTEND_DIR) / "main.js").read_text(encoding="utf-8")
        self.assertNotIn("controller.abort()", api_js)
        self.assertIn("TimeoutError", api_js)
        self.assertIn("selfManaged", main_js)

        # Verify section error isolation in overview when Prometheus is down
        self.upstream.prometheus_down = True
        ov = self.client.get("/api/dashboard/overview").json()
        self.assertIsNone(ov["telemetry"]["cpu_util_percent"])
        self.assertIsNotNone(ov["telemetry"]["error"])
        self.assertTrue(ov["pod_summary"]["available"])
        self.assertTrue(ov["autoscaling"]["available"])

    def test_input_window_monitor_slot_colors_and_scrapes(self) -> None:
        from src.dashboard_backend.service import DashboardAggregator

        agg = self.agg
        base_ts = 1797638400
        bin_statuses = [
            {"timestamp": base_ts + 0 * 900, "timestamp_iso": "2026-12-19T00:00:00Z", "complete": False, "min_scrape_count_15m": 0, "error": "Missing active-pod inventory"},
            {"timestamp": base_ts + 1 * 900, "timestamp_iso": "2026-12-19T00:15:00Z", "complete": True, "min_scrape_count_15m": 60, "error": None},
            {"timestamp": base_ts + 2 * 900, "timestamp_iso": "2026-12-19T00:30:00Z", "complete": False, "min_scrape_count_15m": 0, "error": "Incomplete 15m scrape coverage: 13 unique scrapes < required 50"},
            {"timestamp": base_ts + 3 * 900, "timestamp_iso": "2026-12-19T00:45:00Z", "complete": False, "min_scrape_count_15m": 0, "error": "Missing active-pod inventory"},
        ]
        mon = agg._build_input_window_monitor(
            {
                "readiness_state": "TELEMETRY_INCOMPLETE",
                "complete_bins_available": 1,
                "required_bins": 10,
                "min_scrapes_per_bin": 50,
                "latest_window_anchor_timestamp": "2026-12-19T00:45:00Z",
                "gap_detected": True,
                "bin_statuses": bin_statuses,
            },
            {"available": False},
            float(base_ts + 3 * 900 + 300),
        )
        slots = mon["slots"]
        self.assertEqual(len(slots), 4)
        self.assertEqual(slots[0]["status_color"], "GREY")
        self.assertEqual(slots[1]["status_color"], "GREEN")
        self.assertEqual(slots[1]["scrapes_received"], 60)
        self.assertEqual(slots[2]["status_color"], "RED")
        self.assertEqual(slots[2]["scrapes_received"], 13)
        self.assertEqual(slots[3]["status_color"], "RED")
        self.assertIsNotNone(mon["current_collecting_bin"])
        self.assertEqual(mon["current_collecting_bin"]["status_color"], "YELLOW")


if __name__ == "__main__":
    unittest.main()
