"""Comprehensive Stage 4 tests for the In-Cluster Predictive Autoscaler Service."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import tempfile
from typing import Any, Dict, List
import unittest
import urllib.error

from fastapi.testclient import TestClient

from src.autoscaler.config import (
    AutoscalerConfig,
    KubernetesConfig,
    OPAConfig,
    PredictorConfig,
    PrometheusConfig,
    ScalingPolicyConfig,
    StandbyConfig,
)
from src.autoscaler.opa_validator import RegoOPAValidator
from src.autoscaler_service.app import create_app
from src.autoscaler_service.k8s_incluster import InClusterK8sClient
from src.autoscaler_service.service import AutoscalerServiceRuntime


NOW_EPOCH = 1_797_346_200.0  # 2026-12-15T14:50:00Z


def _make_prediction_payload(
    *,
    available: bool = True,
    status: str = "READY",
    model_tag: str = "bitbrains_bilstm",
    predicted_cpu: Any = 42.0,
    last_cpu: Any = 38.0,
    pred_ts: str = "2026-12-15T14:49:00Z",
    target_ts: str = "2026-12-15T15:00:00Z",
) -> Dict[str, Any]:
    if not available:
        return {
            "available": False,
            "status": status,
            "model_tag": model_tag,
            "complete_bins_available": 0,
            "required_bins": 10,
            "detail": "Waiting for 10 bins",
            "prediction": None,
        }
    return {
        "available": True,
        "status": status,
        "model_name": "Bidirectional LSTM / BiLSTM (Bitbrains VM)",
        "model_tag": model_tag,
        "predicted_cpu_util_percent": predicted_cpu,
        "last_observed_cpu_util_percent": last_cpu,
        "predicted_scaled_value": 1.25,
        "horizon_minutes": 15,
        "target_timestamp": target_ts,
        "prediction_timestamp": pred_ts,
        "inference_latency_ms": 12.5,
        "num_parameters": 140609,
        "input_window": {
            "window_start_iso": "2026-12-15T12:30:00Z",
            "window_end_iso": "2026-12-15T14:45:00Z",
        },
    }


def _make_fake_k8s_client(
    *,
    primary_replicas: int = 1,
    standby_deployed: bool = True,
    standby_spec_replicas: int = 1,
    standby_active: int = 0,
    standby_ready: bool = True,
    api_error: bool = False,
) -> tuple[InClusterK8sClient, List[str], List[str]]:
    seen_urls: List[str] = []
    mutating_errors: List[str] = []

    def _http_get(url: str, _headers: Dict[str, str], _timeout: float) -> str:
        seen_urls.append(url)
        if api_error:
            raise RuntimeError("K8s API connection refused")
        if "/deployments/workload-primary" in url:
            return json.dumps(
                {
                    "spec": {"replicas": primary_replicas},
                    "status": {
                        "replicas": primary_replicas,
                        "readyReplicas": primary_replicas,
                        "availableReplicas": primary_replicas,
                        "updatedReplicas": primary_replicas,
                    },
                    "metadata": {"generation": 3},
                }
            )
        if "/deployments/standby-workload-primary" in url:
            if not standby_deployed:
                raise FileNotFoundError("NotFound: standby deployment absent")
            return json.dumps(
                {
                    "spec": {"replicas": standby_spec_replicas},
                    "status": {
                        "readyReplicas": standby_spec_replicas if standby_ready else 0,
                        "availableReplicas": standby_spec_replicas if standby_ready else 0,
                    },
                }
            )
        if "/pods" in url:
            items = []
            for idx in range(standby_spec_replicas):
                is_active = idx < standby_active
                labels = {
                    "standby-pool": "standby-workload-primary",
                    "standby-state": "active" if is_active else "inactive",
                }
                if is_active:
                    labels["app"] = "workload-primary"
                items.append(
                    {
                        "metadata": {"name": f"standby-workload-primary-pod-{idx}", "labels": labels},
                        "status": {
                            "phase": "Running",
                            "podIP": f"10.244.0.{10 + idx}",
                            "conditions": [{"type": "Ready", "status": "True" if standby_ready else "False"}],
                        },
                    }
                )
            return json.dumps({"items": items})
        if "/endpointslices" in url:
            return json.dumps(
                {
                    "items": [
                        {
                            "endpoints": [
                                {
                                    "addresses": ["10.244.0.8"],
                                    "targetRef": {"name": "workload-primary-0"},
                                    "conditions": {"ready": True, "serving": True},
                                }
                            ]
                        }
                    ]
                }
            )
        return json.dumps({"items": []})

    tmp = tempfile.NamedTemporaryFile("w", delete=False, encoding="utf-8")
    tmp.write("fake-sa-token")
    tmp.close()

    client = InClusterK8sClient(
        api_base_url="https://kubernetes.default.svc",
        token_path=Path(tmp.name),
        ca_path=Path(tmp.name),
        read_only=True,
        http_get_fn=_http_get,
    )

    orig_runner = client.runner

    def _guarded_runner(cmd, timeout_sec):
        res = orig_runner(cmd, timeout_sec)
        if "Blocked mutating Kubernetes verb" in res.stderr:
            mutating_errors.append(res.stderr)
        return res

    client.runner = _guarded_runner  # type: ignore[method-assign]
    return client, seen_urls, mutating_errors


class TestAutoscalerServiceStage4(unittest.TestCase):
    def _runtime(
        self,
        *,
        pred_payload: Dict[str, Any] | None = None,
        pred_error: Exception | None = None,
        k8s_kwargs: Dict[str, Any] | None = None,
        policy_cfg: ScalingPolicyConfig | None = None,
        opa_validator: RegoOPAValidator | None = None,
        last_scale_epoch: float | None = None,
        now_epoch: float = NOW_EPOCH,
    ):
        cfg = AutoscalerConfig(
            prometheus=PrometheusConfig(prometheus_url="http://prometheus:9090"),
            predictor=PredictorConfig(),
            policy=policy_cfg or ScalingPolicyConfig(dry_run=True),
            opa=OPAConfig(),  # Uses local RegoOPAValidator CLI
            kubernetes=KubernetesConfig(),
            standby=StandbyConfig(),
        )
        k8s_client, seen_urls, mut_errs = _make_fake_k8s_client(**(k8s_kwargs or {}))

        def _fetch_pred(_url: str, _timeout: float) -> Dict[str, Any]:
            if pred_error is not None:
                raise pred_error
            assert pred_payload is not None
            return pred_payload

        rt = AutoscalerServiceRuntime(
            cfg=cfg,
            prediction_service_url="http://bilstm-prediction:8004",
            dry_run=True,
            allow_live_mode=False,
            admin_token="secret-op-token",
            k8s_client=k8s_client,
            opa_validator=opa_validator,
            prediction_fetch_fn=_fetch_pred,
            http_health_fn=lambda url, _t: (True, f"OK {url}"),
            time_fn=lambda: now_epoch,
            last_scale_epoch=last_scale_epoch,
        )
        return rt, k8s_client, seen_urls, mut_errs

    def test_01_hold_decision_with_real_opa_allow(self) -> None:
        rt, _, _, mut_errs = self._runtime(pred_payload=_make_prediction_payload(predicted_cpu=42.0))
        client = TestClient(create_app(rt))
        h = client.get("/healthz")
        self.assertEqual(h.status_code, 200)
        self.assertEqual(h.json()["status"], "ok")

        res = client.post("/api/autoscaler/cycle").json()
        self.assertEqual(res["mode"], "DRY_RUN")
        self.assertTrue(res["dry_run"])
        self.assertEqual(res["recommendation"]["decision"], "HOLD")
        self.assertEqual(res["proposed_action"], "HOLD")
        self.assertIn("DRY_RUN_NOOP", res["proposed_actions"])
        self.assertEqual(res["opa_result"]["status"], "OPA_ALLOW")
        self.assertTrue(res["opa_result"]["allowed"])
        self.assertFalse(res["autoscaler_result"]["actuation_executed"])
        self.assertFalse(res["autoscaler_result"]["standby_executed"])
        self.assertEqual(mut_errs, [])

    def test_02_missing_stale_and_invalid_predictions_fail_closed(self) -> None:
        cases = [
            _make_prediction_payload(available=False, status="WAITING_FOR_10_BINS"),
            _make_prediction_payload(pred_ts="2026-12-15T14:00:00Z", target_ts="2026-12-15T14:15:00Z"),
            _make_prediction_payload(predicted_cpu=float("nan")),
            _make_prediction_payload(predicted_cpu=-1.0),
            _make_prediction_payload(predicted_cpu=120.0),
            _make_prediction_payload(model_tag="synthetic_lstm"),
        ]
        for bad in cases:
            with self.subTest(bad=bad):
                rt, _, _, _ = self._runtime(pred_payload=bad)
                client = TestClient(create_app(rt))
                res = client.post("/api/autoscaler/cycle").json()
                self.assertEqual(res["cycle_status"], "PREDICTION_UNAVAILABLE")
                self.assertEqual(res["proposed_action"], "PREDICTION_UNAVAILABLE")
                self.assertIsNone(res["opa_result"])
                self.assertIsNone(res["autoscaler_result"])

    def test_03_standby_activation_and_deactivation_distinction(self) -> None:
        # 1 warm ready standby pod + 1 primary pod, predicted CPU 75% -> recommended 2 -> STANDBY_ACTIVATION only
        rt_up, _, _, mut_up = self._runtime(
            pred_payload=_make_prediction_payload(predicted_cpu=75.0),
            k8s_kwargs={"primary_replicas": 1, "standby_spec_replicas": 1, "standby_active": 0, "standby_ready": True},
        )
        res_up = TestClient(create_app(rt_up)).post("/api/autoscaler/cycle").json()
        self.assertEqual(res_up["recommendation"]["decision"], "SCALE_UP")
        self.assertEqual(res_up["recommendation"]["recommended_replicas"], 2)
        self.assertEqual(res_up["opa_result"]["status"], "OPA_ALLOW")
        self.assertEqual(res_up["proposed_action"], "STANDBY_ACTIVATION")
        self.assertEqual(res_up["proposed_actions"], ["STANDBY_ACTIVATION"])
        self.assertEqual(res_up["autoscaler_result"]["execution_action"], "DRY_RUN_NOOP")
        self.assertEqual(res_up["autoscaler_result"]["standby_action"], "DRY_RUN_STANDBY_ACTIVATE")
        self.assertFalse(res_up["autoscaler_result"]["standby_executed"])
        self.assertEqual(mut_up, [])

        # 1 active standby pod + 1 primary pod, predicted CPU 20% -> recommended 1 -> STANDBY_DEACTIVATION
        rt_dn, _, _, mut_dn = self._runtime(
            pred_payload=_make_prediction_payload(predicted_cpu=20.0),
            k8s_kwargs={"primary_replicas": 1, "standby_spec_replicas": 1, "standby_active": 1, "standby_ready": True},
        )
        res_dn = TestClient(create_app(rt_dn)).post("/api/autoscaler/cycle").json()
        self.assertEqual(res_dn["recommendation"]["decision"], "SCALE_DOWN")
        self.assertEqual(res_dn["recommendation"]["recommended_replicas"], 1)
        self.assertEqual(res_dn["opa_result"]["status"], "OPA_ALLOW")
        self.assertEqual(res_dn["proposed_action"], "STANDBY_DEACTIVATION")
        self.assertFalse(res_dn["autoscaler_result"]["standby_executed"])
        self.assertEqual(mut_dn, [])

    def test_04_deployment_scale_up_and_scale_down_when_standby_absent(self) -> None:
        rt_up, _, _, _ = self._runtime(
            pred_payload=_make_prediction_payload(predicted_cpu=80.0),
            k8s_kwargs={"primary_replicas": 1, "standby_deployed": False, "standby_spec_replicas": 0},
        )
        res_up = TestClient(create_app(rt_up)).post("/api/autoscaler/cycle").json()
        self.assertEqual(res_up["proposed_action"], "DEPLOYMENT_SCALE_UP")
        self.assertEqual(res_up["autoscaler_result"]["execution_action"], "DRY_RUN_SCALE_UP")
        self.assertFalse(res_up["autoscaler_result"]["actuation_executed"])

        rt_dn, _, _, _ = self._runtime(
            pred_payload=_make_prediction_payload(predicted_cpu=15.0),
            k8s_kwargs={"primary_replicas": 2, "standby_deployed": False, "standby_spec_replicas": 0},
        )
        res_dn = TestClient(create_app(rt_dn)).post("/api/autoscaler/cycle").json()
        self.assertEqual(res_dn["proposed_action"], "DEPLOYMENT_SCALE_DOWN")
        self.assertEqual(res_dn["autoscaler_result"]["execution_action"], "DRY_RUN_SCALE_DOWN")
        self.assertFalse(res_dn["autoscaler_result"]["actuation_executed"])

    def test_05_opa_deny_and_timeout_malformed_fail_closed(self) -> None:
        # Wrong target CPU -> OPA DENY
        bad_target = ScalingPolicyConfig(target_cpu_util_percent=60.0, scale_up_threshold_percent=65.0, dry_run=True)
        rt_deny, _, _, _ = self._runtime(
            pred_payload=_make_prediction_payload(predicted_cpu=75.0),
            policy_cfg=bad_target,
        )
        res_deny = TestClient(create_app(rt_deny)).post("/api/autoscaler/cycle").json()
        self.assertEqual(res_deny["opa_result"]["status"], "OPA_DENY")
        self.assertFalse(res_deny["opa_result"]["allowed"])
        self.assertEqual(res_deny["proposed_action"], "OPA_DENY")
        self.assertEqual(res_deny["autoscaler_result"]["execution_action"], "BLOCKED")

        # OPA timeout / malformed HTTP response -> OPA_ERROR -> fail-closed OPA_DENY
        bad_opa_cfg = OPAConfig(opa_server_url="http://127.0.0.1:9/v1/data/autoscaler/policy/result", timeout_sec=0.1)
        rt_err, _, _, _ = self._runtime(
            pred_payload=_make_prediction_payload(predicted_cpu=75.0),
            opa_validator=RegoOPAValidator(bad_opa_cfg, ScalingPolicyConfig(dry_run=True)),
        )
        res_err = TestClient(create_app(rt_err)).post("/api/autoscaler/cycle").json()
        self.assertEqual(res_err["opa_result"]["status"], "OPA_ERROR")
        self.assertFalse(res_err["opa_result"]["allowed"])
        self.assertEqual(res_err["proposed_action"], "OPA_DENY")
        self.assertFalse(res_err["autoscaler_result"]["actuation_executed"])

    def test_06_cooldown_and_replica_bounds_enforced(self) -> None:
        rt_cd, _, _, _ = self._runtime(
            pred_payload=_make_prediction_payload(predicted_cpu=85.0),
            last_scale_epoch=NOW_EPOCH - 120.0,
        )
        res_cd = TestClient(create_app(rt_cd)).post("/api/autoscaler/cycle").json()
        self.assertEqual(res_cd["recommendation"]["decision"], "HOLD_COOLDOWN")
        self.assertEqual(res_cd["proposed_action"], "HOLD")
        self.assertTrue(res_cd["cooldown_state"]["cooldown_active"])

        # Replica upper bound cap: 1 replica @ 400% -> raw 8 -> capped to max_replicas=5
        rt_cap, _, _, _ = self._runtime(
            pred_payload=_make_prediction_payload(predicted_cpu=99.0),
            k8s_kwargs={"primary_replicas": 4, "standby_deployed": False, "standby_spec_replicas": 0},
        )
        res_cap = TestClient(create_app(rt_cap)).post("/api/autoscaler/cycle").json()
        self.assertLessEqual(res_cap["recommendation"]["recommended_replicas"], 5)
        self.assertEqual(res_cap["opa_result"]["status"], "OPA_ALLOW")

    def test_07_mode_auth_guard_history_dependencies_and_concurrency(self) -> None:
        # Unreachable prediction service + mode security checks + history recording
        rt_down, _, _, _ = self._runtime(pred_error=urllib.error.URLError("Connection refused"))
        c_down = TestClient(create_app(rt_down))
        self.assertFalse(c_down.get("/api/autoscaler/latest").json()["available"])
        r_down = c_down.post("/api/autoscaler/cycle").json()
        self.assertEqual(r_down["proposed_action"], "PREDICTION_UNAVAILABLE")
        self.assertEqual(c_down.get("/api/autoscaler/history").json()["count"], 1)

        # Auth and Stage 4 live-mode disabled guard
        self.assertEqual(c_down.post("/api/autoscaler/mode", json={"dry_run": False}).status_code, 401)
        self.assertEqual(
            c_down.post(
                "/api/autoscaler/mode",
                json={"dry_run": False},
                headers={"Authorization": "Bearer secret-op-token"},
            ).status_code,
            403,
        )
        self.assertTrue(c_down.get("/api/autoscaler/status").json()["dry_run"])

        # K8s API error fails closed cleanly
        rt_k8s_err, _, _, _ = self._runtime(
            pred_payload=_make_prediction_payload(predicted_cpu=42.0),
            k8s_kwargs={"api_error": True},
        )
        res_kerr = TestClient(create_app(rt_k8s_err)).post("/api/autoscaler/cycle").json()
        self.assertEqual(res_kerr["cycle_status"], "K8S_READ_ERROR")

        # Overlapping cycle lock -> second simultaneous POST returns 409 Conflict
        entered = threading.Event()
        release = threading.Event()

        def _slow_pred(_u: str, _t: float) -> Dict[str, Any]:
            entered.set()
            release.wait(timeout=3.0)
            return _make_prediction_payload(predicted_cpu=42.0)

        rt_lock, _, _, _ = self._runtime(pred_payload=_make_prediction_payload())
        rt_lock._prediction_fetch_fn = _slow_pred
        c_lock = TestClient(create_app(rt_lock))
        t1_out: list[int] = []

        def _run1() -> None:
            t1_out.append(c_lock.post("/api/autoscaler/cycle").status_code)

        th = threading.Thread(target=_run1)
        th.start()
        self.assertTrue(entered.wait(timeout=2.0))
        r_conflict = c_lock.post("/api/autoscaler/cycle")
        self.assertEqual(r_conflict.status_code, 409)
        release.set()
        th.join(timeout=3.0)
        self.assertEqual(t1_out, [200])

    def test_08_mutating_verb_blocked_and_malformed_opa_http_rejected(self) -> None:
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import socket

        # Malformed OPA HTTP server returning invalid payload (no "result" dict)
        class BadOPA(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:
                return
            def do_POST(self) -> None:
                body = b'{"bad": true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = HTTPServer(("127.0.0.1", 0), BadOPA)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            bad_opa = RegoOPAValidator(
                OPAConfig(opa_server_url=f"http://127.0.0.1:{port}/v1/data/autoscaler/policy/result"),
                ScalingPolicyConfig(dry_run=True),
            )
            rt, k8s_c, _, _ = self._runtime(
                pred_payload=_make_prediction_payload(predicted_cpu=42.0),
                opa_validator=bad_opa,
            )
            res = TestClient(create_app(rt)).post("/api/autoscaler/cycle").json()
            self.assertEqual(res["opa_result"]["status"], "OPA_ERROR")
            self.assertEqual(res["proposed_action"], "OPA_DENY")
            self.assertFalse(res["autoscaler_result"]["actuation_executed"])

            # Mutating kubectl verbs must always be blocked by the in-cluster read-only adapter
            mut_proc = k8s_c.runner(["kubectl", "patch", "deployment", "workload-primary", "-n", "lstm-experiments"], 5.0)
            self.assertEqual(mut_proc.returncode, 1)
            self.assertIn("Blocked mutating", mut_proc.stderr)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_09_phase2_scoped_https_patch_and_permanent_blocklist(self) -> None:
        patch_calls: List[tuple[str, Dict[str, str], str]] = []
        tmp = tempfile.NamedTemporaryFile(delete=False)
        tmp.write(b"fake-sa-token")
        tmp.close()

        def _fake_patch(url: str, headers: Dict[str, str], body: str, _t: float) -> str:
            patch_calls.append((url, headers, body))
            return body

        client = InClusterK8sClient(
            api_base_url="https://kubernetes.default.svc",
            token_path=Path(tmp.name),
            ca_path=Path(tmp.name),
            read_only=True,
            http_get_fn=lambda url, _h, _t: json.dumps({"items": [], "url": url}),
            http_patch_fn=_fake_patch,
        )

        # Read-only mode permits GET but rejects authorized PATCH & label
        self.assertEqual(client.runner(["kubectl", "get", "deployments", "-n", "lstm-experiments", "-o", "json"], 5.0).returncode, 0)
        ro_patch = client.runner(
            ["kubectl", "patch", "deployment", "workload-primary", "-n", "lstm-experiments", "--subresource=scale", "--type=merge", "-p", '{"spec":{"replicas":2}}'],
            5.0,
        )
        self.assertEqual(ro_patch.returncode, 1)
        self.assertEqual(len(patch_calls), 0)

        # Enable write scope (simulating authenticated switch to LIVE mode)
        client.read_only = False

        # Authorized Deployment scale patches succeed cleanly
        p_prim = client.runner(
            ["kubectl", "patch", "deployment", "workload-primary", "-n", "lstm-experiments", "--subresource=scale", "--type=merge", "-p", '{"spec":{"replicas":2}}'],
            5.0,
        )
        self.assertEqual(p_prim.returncode, 0, p_prim.stderr)
        p_stby = client.runner(
            ["kubectl", "patch", "deployment", "standby-workload-primary", "-n", "lstm-experiments", "--subresource=scale", "--type=merge", "-p", '{"spec":{"replicas":1}}'],
            5.0,
        )
        self.assertEqual(p_stby.returncode, 0, p_stby.stderr)

        # Authorized standby pod label promotion and deactivation succeed
        l_act = client.runner(
            ["kubectl", "label", "pod", "standby-workload-primary-abc-123", "-n", "lstm-experiments", "app=workload-primary", "standby-state=active", "--overwrite"],
            5.0,
        )
        self.assertEqual(l_act.returncode, 0, l_act.stderr)
        l_deact = client.runner(
            ["kubectl", "label", "pod", "standby-workload-primary-abc-123", "-n", "lstm-experiments", "app-", "standby-state=inactive", "--overwrite"],
            5.0,
        )
        self.assertEqual(l_deact.returncode, 0, l_deact.stderr)

        self.assertEqual(len(patch_calls), 4)
        self.assertEqual(patch_calls[0][0], "https://kubernetes.default.svc/apis/apps/v1/namespaces/lstm-experiments/deployments/workload-primary/scale")
        self.assertEqual(patch_calls[0][1]["Content-Type"], "application/merge-patch+json")
        self.assertEqual(json.loads(patch_calls[0][2]), {"spec": {"replicas": 2}})
        self.assertEqual(patch_calls[2][0], "https://kubernetes.default.svc/api/v1/namespaces/lstm-experiments/pods/standby-workload-primary-abc-123")
        self.assertEqual(json.loads(patch_calls[2][2]), {"metadata": {"labels": {"app": "workload-primary", "standby-state": "active"}}})
        self.assertEqual(json.loads(patch_calls[3][2]), {"metadata": {"labels": {"app": None, "standby-state": "inactive"}}})

        # Permanent blocklist: delete, create, apply, replace, scale ALWAYS rejected even when read_only=False
        for forbidden_cmd in (
            ["kubectl", "delete", "pod", "standby-workload-primary-abc-123", "-n", "lstm-experiments"],
            ["kubectl", "create", "deployment", "evil", "-n", "lstm-experiments"],
            ["kubectl", "apply", "-f", "evil.yaml"],
            ["kubectl", "replace", "-f", "evil.yaml"],
            ["kubectl", "scale", "deployment/workload-primary", "--replicas=3"],
        ):
            res = client.runner(forbidden_cmd, 5.0)
            self.assertEqual(res.returncode, 1)
            self.assertIn("Permanently blocked", res.stderr)

        # Out-of-scope targets, non-scale patches, and unauthorized pod labels ALWAYS rejected
        for unauthorized_cmd in (
            ["kubectl", "patch", "deployment", "workload-secondary", "-n", "lstm-experiments", "--subresource=scale", "--type=merge", "-p", '{"spec":{"replicas":2}}'],
            ["kubectl", "patch", "deployment", "workload-primary", "-n", "project-system", "--subresource=scale", "--type=merge", "-p", '{"spec":{"replicas":2}}'],
            ["kubectl", "patch", "deployment", "workload-primary", "-n", "lstm-experiments", "--type=merge", "-p", '{"spec":{"replicas":2}}'],
            ["kubectl", "patch", "deployment", "workload-primary", "-n", "lstm-experiments", "--subresource=scale", "--type=merge", "-p", '{"spec":{"replicas":2,"template":{}}}'],
            ["kubectl", "label", "pod", "workload-primary-xyz", "-n", "lstm-experiments", "app=workload-primary", "--overwrite"],
            ["kubectl", "label", "pod", "standby-workload-primary-abc-123", "-n", "lstm-experiments", "role=admin", "--overwrite"],
            ["kubectl", "label", "pod", "standby-workload-primary-abc-123", "-n", "lstm-experiments", "standby-state=deleted", "--overwrite"],
        ):
            res = client.runner(unauthorized_cmd, 5.0)
            self.assertEqual(res.returncode, 1)
        self.assertEqual(len(patch_calls), 4)

    def test_10_phase2_allow_live_mode_requires_auth_and_defaults_dry_run(self) -> None:
        cfg = AutoscalerConfig(
            prometheus=PrometheusConfig(prometheus_url="http://prometheus:9090"),
            predictor=PredictorConfig(),
            policy=ScalingPolicyConfig(dry_run=True),
            opa=OPAConfig(),
            kubernetes=KubernetesConfig(),
            standby=StandbyConfig(),
        )
        k8s_client, _, _ = _make_fake_k8s_client()
        rt = AutoscalerServiceRuntime(
            cfg=cfg,
            prediction_service_url="http://bilstm-prediction:8004",
            dry_run=True,
            allow_live_mode=True,
            admin_token="stage6-live-op-secret",
            k8s_client=k8s_client,
            prediction_fetch_fn=lambda _u, _t: _make_prediction_payload(predicted_cpu=42.0),
            http_health_fn=lambda u, _t: (True, f"OK {u}"),
            time_fn=lambda: NOW_EPOCH,
        )
        # Default startup mode MUST remain DRY_RUN even when ALLOW_LIVE_MODE=true
        self.assertTrue(rt.dry_run)
        self.assertTrue(rt.k8s_client.read_only)

        app_client = TestClient(create_app(rt))
        self.assertEqual(app_client.post("/api/autoscaler/mode", json={"dry_run": False}).status_code, 401)
        self.assertEqual(
            app_client.post(
                "/api/autoscaler/mode",
                json={"dry_run": False},
                headers={"Authorization": "Bearer wrong"},
            ).status_code,
            401,
        )

        # Authorized operator toggles LIVE -> DRY_RUN cleanly
        ok_live = app_client.post(
            "/api/autoscaler/mode",
            json={"dry_run": False},
            headers={"Authorization": "Bearer stage6-live-op-secret"},
        )
        self.assertEqual(ok_live.status_code, 200)
        self.assertEqual(ok_live.json()["mode"], "LIVE")
        self.assertFalse(rt.k8s_client.read_only)

        ok_dry = app_client.post(
            "/api/autoscaler/mode",
            json={"dry_run": True},
            headers={"Authorization": "Bearer stage6-live-op-secret"},
        )
        self.assertEqual(ok_dry.status_code, 200)
        self.assertEqual(ok_dry.json()["mode"], "DRY_RUN")
        self.assertTrue(rt.k8s_client.read_only)


if __name__ == "__main__":
    unittest.main()
