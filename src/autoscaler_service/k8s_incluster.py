"""In-cluster Kubernetes API adapter supporting read-only DRY_RUN and scoped LIVE PATCH.

Allows `KubectlAppsV1Actuator` and `KubectlStandbyPodManager` to read live Deployments,
Pods, ReplicaSets, Services, EndpointSlices, and Events directly via the mounted
ServiceAccount token without embedding a `kubectl` binary.

When `read_only=False` (explicitly enabled via authenticated LIVE mode switch), only
scoped Deployment scale-subresource `PATCH` and standby Pod label `PATCH` operations are
permitted. Destructive or broader verbs (`delete`, `create`, `apply`, `replace`) remain
permanently blocked regardless of mode.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import ssl
import subprocess
from typing import Any, Callable, Dict, FrozenSet, Optional, Sequence, Tuple
import urllib.error
import urllib.parse
import urllib.request


SA_TOKEN_PATH = Path("/var/run/secrets/kubernetes.io/serviceaccount/token")
SA_CA_PATH = Path("/var/run/secrets/kubernetes.io/serviceaccount/ca.crt")

_PERMANENTLY_BLOCKED_VERBS: FrozenSet[str] = frozenset(
    {"delete", "create", "apply", "replace", "scale", "exec", "port-forward", "proxy"}
)
_MUTATING_VERBS: FrozenSet[str] = frozenset({"patch", "label"}) | _PERMANENTLY_BLOCKED_VERBS


class InClusterK8sClient:
    """Minimal HTTPS client for Kubernetes in-cluster ServiceAccount API queries and scoped PATCHes."""

    def __init__(
        self,
        api_base_url: Optional[str] = None,
        token_path: Path = SA_TOKEN_PATH,
        ca_path: Path = SA_CA_PATH,
        read_only: bool = True,
        http_get_fn: Optional[Callable[[str, Dict[str, str], float], str]] = None,
        http_patch_fn: Optional[Callable[[str, Dict[str, str], str, float], str]] = None,
        allowed_namespaces: Sequence[str] = ("lstm-experiments",),
        allowed_scale_deployments: Sequence[str] = ("workload-primary", "standby-workload-primary"),
        allowed_standby_pod_prefix: str = "standby-workload-primary-",
        traffic_label_key: str = "app",
        traffic_label_value: str = "workload-primary",
        state_label_key: str = "standby-state",
    ) -> None:
        host = os.getenv("KUBERNETES_SERVICE_HOST", "kubernetes.default.svc")
        port = os.getenv("KUBERNETES_SERVICE_PORT", "443")
        default_url = f"https://{host}:{port}"
        self.api_base_url = (api_base_url or os.getenv("KUBERNETES_API_URL") or default_url).rstrip("/")
        self.token_path = token_path
        self.ca_path = ca_path
        self.read_only = bool(read_only)
        self._http_get_fn = http_get_fn or self._default_https_get
        self._http_patch_fn = http_patch_fn or self._default_https_patch
        self.allowed_namespaces: FrozenSet[str] = frozenset(str(ns) for ns in allowed_namespaces if ns)
        self.allowed_scale_deployments: FrozenSet[str] = frozenset(
            str(dep) for dep in allowed_scale_deployments if dep
        )
        self.allowed_standby_pod_prefix = str(allowed_standby_pod_prefix)
        self.traffic_label_key = str(traffic_label_key)
        self.traffic_label_value = str(traffic_label_value)
        self.state_label_key = str(state_label_key)

    def _read_token(self) -> str:
        if not self.token_path.exists():
            raise OSError(f"ServiceAccount token not found: {self.token_path}")
        return self.token_path.read_text(encoding="utf-8").strip()

    def _ssl_context(self) -> ssl.SSLContext:
        return ssl.create_default_context(
            cafile=str(self.ca_path) if self.ca_path.exists() else None
        )

    def _default_https_get(self, url: str, headers: Dict[str, str], timeout_sec: float) -> str:
        req = urllib.request.Request(url, headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=timeout_sec, context=self._ssl_context()) as resp:
            return resp.read().decode("utf-8")

    def _default_https_patch(
        self, url: str, headers: Dict[str, str], body: str, timeout_sec: float
    ) -> str:
        req = urllib.request.Request(
            url,
            data=body.encode("utf-8"),
            headers=headers,
            method="PATCH",
        )
        with urllib.request.urlopen(req, timeout=timeout_sec, context=self._ssl_context()) as resp:
            return resp.read().decode("utf-8")

    def get_json_text(self, api_path: str, timeout_sec: float = 10.0) -> str:
        token = self._read_token()
        url = f"{self.api_base_url}{api_path}"
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
        }
        try:
            return self._http_get_fn(url, headers, timeout_sec)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            if exc.code == 404:
                raise FileNotFoundError(f"NotFound ({exc.code}): {body}") from exc
            raise RuntimeError(f"K8s API HTTP {exc.code}: {body}") from exc

    def patch_json_text(
        self,
        api_path: str,
        patch_payload: Dict[str, Any],
        timeout_sec: float = 10.0,
    ) -> str:
        """Send an RFC 7396 merge-patch request ONLY when `read_only` is False."""
        if self.read_only:
            raise PermissionError("Blocked HTTPS PATCH while InClusterK8sClient.read_only=True.")
        token = self._read_token()
        url = f"{self.api_base_url}{api_path}"
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
            "Content-Type": "application/merge-patch+json",
        }
        body = json.dumps(patch_payload)
        try:
            return self._http_patch_fn(url, headers, body, timeout_sec)
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            if exc.code == 404:
                raise FileNotFoundError(f"NotFound ({exc.code}): {err_body}") from exc
            raise RuntimeError(f"K8s API HTTP {exc.code}: {err_body}") from exc

    def _build_api_path(self, args: Sequence[str]) -> str:
        if len(args) < 3 or args[0] != "get":
            raise PermissionError(f"Unsupported or disallowed Kubernetes command in read-only adapter: {args}")

        resource = args[1].lower()
        rest = list(args[2:])

        name: Optional[str] = None
        if rest and not rest[0].startswith("-"):
            name = rest.pop(0)

        namespace = "default"
        label_selector: Optional[str] = None
        i = 0
        while i < len(rest):
            tok = rest[i]
            if tok == "-n" and i + 1 < len(rest):
                namespace = rest[i + 1]
                i += 2
            elif tok == "-l" and i + 1 < len(rest):
                label_selector = rest[i + 1]
                i += 2
            elif tok in ("-o", "json"):
                i += 1
            else:
                i += 1

        if resource in ("deployment", "deployments"):
            base = f"/apis/apps/v1/namespaces/{namespace}/deployments"
        elif resource in ("replicaset", "replicasets"):
            base = f"/apis/apps/v1/namespaces/{namespace}/replicasets"
        elif resource in ("pod", "pods"):
            base = f"/api/v1/namespaces/{namespace}/pods"
        elif resource in ("service", "services"):
            base = f"/api/v1/namespaces/{namespace}/services"
        elif resource in ("event", "events"):
            base = f"/api/v1/namespaces/{namespace}/events"
        elif resource in ("endpointslice", "endpointslices"):
            base = f"/apis/discovery.k8s.io/v1/namespaces/{namespace}/endpointslices"
        else:
            raise ValueError(f"Unsupported Kubernetes resource '{resource}'")

        if name:
            base = f"{base}/{urllib.parse.quote(name)}"
        if label_selector:
            base = f"{base}?{urllib.parse.urlencode({'labelSelector': label_selector})}"
        return base

    def _build_scale_patch_request(self, args: Sequence[str]) -> Tuple[str, Dict[str, Any]]:
        """Parse and strictly validate `patch deployment <name> -n <ns> --subresource=scale --type=merge -p <json>`."""
        if len(args) < 3 or args[0] != "patch" or args[1].lower() not in ("deployment", "deployments"):
            raise PermissionError(f"Only scoped Deployment scale patches are permitted, got: {args}")

        dep_name = args[2]
        rest = list(args[3:])
        namespace: Optional[str] = None
        subresource: Optional[str] = None
        patch_type: Optional[str] = None
        patch_raw: Optional[str] = None

        i = 0
        while i < len(rest):
            tok = rest[i]
            if tok == "-n" and i + 1 < len(rest):
                namespace = rest[i + 1]
                i += 2
            elif tok.startswith("--subresource="):
                subresource = tok.split("=", 1)[1]
                i += 1
            elif tok.startswith("--type="):
                patch_type = tok.split("=", 1)[1]
                i += 1
            elif tok == "-p" and i + 1 < len(rest):
                patch_raw = rest[i + 1]
                i += 2
            else:
                raise PermissionError(f"Unsupported argument '{tok}' in Deployment scale patch.")

        if not namespace or namespace not in self.allowed_namespaces:
            raise PermissionError(
                f"Rejected Deployment patch in unauthorized namespace '{namespace}'; allowed={sorted(self.allowed_namespaces)}."
            )
        if dep_name not in self.allowed_scale_deployments:
            raise PermissionError(
                f"Rejected scale patch for unauthorized Deployment '{dep_name}'; allowed={sorted(self.allowed_scale_deployments)}."
            )
        if subresource != "scale" or patch_type != "merge" or patch_raw is None:
            raise PermissionError("Deployment patch requires --subresource=scale, --type=merge, and -p payload.")

        try:
            parsed = json.loads(patch_raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in -p scale patch payload: {exc}") from exc

        spec = parsed.get("spec") if isinstance(parsed, dict) else None
        if (
            not isinstance(parsed, dict)
            or set(parsed.keys()) != {"spec"}
            or not isinstance(spec, dict)
            or set(spec.keys()) != {"replicas"}
        ):
            raise PermissionError("Scale patch payload may modify only {'spec': {'replicas': <int>}}.")
        replicas = spec["replicas"]
        if isinstance(replicas, bool) or not isinstance(replicas, int) or replicas < 1:
            raise ValueError(f"Invalid scale replicas value: {replicas!r}")

        api_path = (
            f"/apis/apps/v1/namespaces/{urllib.parse.quote(namespace)}"
            f"/deployments/{urllib.parse.quote(dep_name)}/scale"
        )
        return api_path, {"spec": {"replicas": replicas}}

    def _build_pod_label_patch_request(self, args: Sequence[str]) -> Tuple[str, Dict[str, Any]]:
        """Parse and strictly validate `label pod <name> -n <ns> <label_ops...> [--overwrite]`."""
        if len(args) < 4 or args[0] != "label" or args[1].lower() not in ("pod", "pods"):
            raise PermissionError(f"Only scoped Pod label patches are permitted, got: {args}")

        pod_name = args[2]
        rest = list(args[3:])
        namespace: Optional[str] = None
        label_ops: list[str] = []

        i = 0
        while i < len(rest):
            tok = rest[i]
            if tok == "-n" and i + 1 < len(rest):
                namespace = rest[i + 1]
                i += 2
            elif tok == "--overwrite":
                i += 1
            elif tok.startswith("-"):
                raise PermissionError(f"Unsupported flag '{tok}' in Pod label command.")
            else:
                label_ops.append(tok)
                i += 1

        if not namespace or namespace not in self.allowed_namespaces:
            raise PermissionError(
                f"Rejected Pod label patch in unauthorized namespace '{namespace}'; allowed={sorted(self.allowed_namespaces)}."
            )
        if not pod_name.startswith(self.allowed_standby_pod_prefix):
            raise PermissionError(
                f"Rejected Pod label patch for non-standby Pod '{pod_name}'; required prefix='{self.allowed_standby_pod_prefix}'."
            )
        if not label_ops:
            raise ValueError("No label updates provided for standby Pod.")

        labels_patch: Dict[str, Optional[str]] = {}
        for op in label_ops:
            if op.endswith("-") and "=" not in op:
                key = op[:-1]
                if key != self.traffic_label_key:
                    raise PermissionError(f"Removal allowed only for '{self.traffic_label_key}-', got '{op}'.")
                labels_patch[key] = None
            elif "=" in op:
                key, val = op.split("=", 1)
                if key == self.traffic_label_key:
                    if val != self.traffic_label_value:
                        raise PermissionError(f"Invalid traffic label value '{op}'.")
                    labels_patch[key] = val
                elif key == self.state_label_key:
                    if val not in ("active", "inactive"):
                        raise PermissionError(f"Invalid standby state label '{op}'.")
                    labels_patch[key] = val
                else:
                    raise PermissionError(f"Unauthorized label key '{key}' in Pod label patch.")
            else:
                raise ValueError(f"Malformed Pod label specification '{op}'.")

        api_path = f"/api/v1/namespaces/{urllib.parse.quote(namespace)}/pods/{urllib.parse.quote(pod_name)}"
        return api_path, {"metadata": {"labels": labels_patch}}

    def runner(self, cmd: Sequence[str], timeout_sec: float) -> subprocess.CompletedProcess[str]:
        """Drop-in `runner_fn` for `KubectlAppsV1Actuator` and `KubectlStandbyPodManager`."""
        args = list(cmd[1:]) if cmd and str(cmd[0]).endswith("kubectl") else list(cmd)
        if not args:
            return subprocess.CompletedProcess(list(cmd), 1, "", "Empty kubectl arguments")

        verb = args[0].lower()
        if verb in _PERMANENTLY_BLOCKED_VERBS:
            return subprocess.CompletedProcess(
                list(cmd),
                1,
                "",
                f"Permanently blocked Kubernetes verb '{verb}' in in-cluster autoscaler adapter.",
            )

        if verb in _MUTATING_VERBS and self.read_only:
            return subprocess.CompletedProcess(
                list(cmd),
                1,
                "",
                f"Blocked mutating Kubernetes verb '{verb}' in read-only/dry-run in-cluster adapter.",
            )

        try:
            if verb == "patch":
                api_path, patch_payload = self._build_scale_patch_request(args)
                body = self.patch_json_text(api_path, patch_payload, timeout_sec=timeout_sec)
                return subprocess.CompletedProcess(list(cmd), 0, body, "")
            if verb == "label":
                api_path, patch_payload = self._build_pod_label_patch_request(args)
                body = self.patch_json_text(api_path, patch_payload, timeout_sec=timeout_sec)
                return subprocess.CompletedProcess(list(cmd), 0, body, "")

            api_path = self._build_api_path(args)
            body = self.get_json_text(api_path, timeout_sec=timeout_sec)
            return subprocess.CompletedProcess(list(cmd), 0, body, "")
        except FileNotFoundError as exc:
            return subprocess.CompletedProcess(list(cmd), 1, "", str(exc))
        except Exception as exc:
            return subprocess.CompletedProcess(list(cmd), 1, "", str(exc))

    def probe_readonly_resources(self, namespace: str) -> Dict[str, Any]:
        """Verify read-only access across Pods, Deployments, ReplicaSets, Services, EndpointSlices, Events."""
        summary: Dict[str, Any] = {"namespace": namespace, "ok": True, "counts": {}, "errors": {}}
        for res in ("pods", "deployments", "replicasets", "services", "endpointslices", "events"):
            proc = self.runner(["kubectl", "get", res, "-n", namespace, "-o", "json"], timeout_sec=5.0)
            if proc.returncode != 0:
                summary["ok"] = False
                summary["errors"][res] = proc.stderr
                continue
            try:
                parsed = json.loads(proc.stdout)
                items = parsed.get("items") or []
                summary["counts"][res] = len(items) if isinstance(items, list) else 0
            except json.JSONDecodeError as exc:
                summary["ok"] = False
                summary["errors"][res] = str(exc)
        return summary
