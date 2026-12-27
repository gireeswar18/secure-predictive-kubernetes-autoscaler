"""Read-only Kubernetes API and kubelet proxy client using Python stdlib."""

import json
import os
import re
import ssl
from typing import Any, Dict, List, Optional
import urllib.error
import urllib.request

from k8s_exporter.config import ExporterConfig


_CPU_RE = re.compile(r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(n|u|m)?\s*$")
_MEM_RE = re.compile(
    r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(Ki|Mi|Gi|Ti|Pi|Ei|K|k|M|G|T|P|E|m)?\s*$"
)

_CPU_SUFFIX_SCALE = {
    None: 1.0,
    "n": 1e-9,
    "u": 1e-6,
    "m": 1e-3,
}

_MEM_SUFFIX_SCALE = {
    None: 1.0,
    "m": 1e-3,
    "k": 1e3,
    "K": 1e3,
    "M": 1e6,
    "G": 1e9,
    "T": 1e12,
    "P": 1e15,
    "E": 1e18,
    "Ki": 1024.0,
    "Mi": 1024.0 ** 2,
    "Gi": 1024.0 ** 3,
    "Ti": 1024.0 ** 4,
    "Pi": 1024.0 ** 5,
    "Ei": 1024.0 ** 6,
}


def parse_cpu_quantity(raw: Any) -> Optional[float]:
    """Parse a Kubernetes CPU quantity string (e.g. '200m', '1.5', '500000000n') into cores."""
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if val >= 0.0 else None
    match = _CPU_RE.match(str(raw))
    if not match:
        return None
    num = float(match.group(1))
    scale = _CPU_SUFFIX_SCALE[match.group(2)]
    val = num * scale
    return val if val >= 0.0 else None


def parse_memory_quantity(raw: Any) -> Optional[float]:
    """Parse a Kubernetes memory quantity string (e.g. '64Mi', '1Gi', '512M') into bytes."""
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if val >= 0.0 else None
    match = _MEM_RE.match(str(raw))
    if not match:
        return None
    num = float(match.group(1))
    scale = _MEM_SUFFIX_SCALE[match.group(2)]
    val = num * scale
    return val if val >= 0.0 else None


class K8sApiClient:
    """Lightweight read-only client for Kubernetes Pod/Node APIs and kubelet endpoints."""

    def __init__(self, cfg: ExporterConfig) -> None:
        self.cfg = cfg
        self.base_url = cfg.api_server_url.rstrip("/")
        self._ssl_ctx = self._build_ssl_context()

    def _build_ssl_context(self) -> Optional[ssl.SSLContext]:
        if not self.base_url.startswith("https://"):
            return None
        if not self.cfg.verify_tls:
            return ssl._create_unverified_context()
        if self.cfg.ca_cert_path and os.path.exists(self.cfg.ca_cert_path):
            return ssl.create_default_context(cafile=self.cfg.ca_cert_path)
        return ssl.create_default_context()

    def _get_token(self) -> Optional[str]:
        if self.cfg.bearer_token:
            return self.cfg.bearer_token.strip()
        if self.cfg.service_account_token_path and os.path.exists(self.cfg.service_account_token_path):
            with open(self.cfg.service_account_token_path, "r", encoding="utf-8") as f:
                return f.read().strip()
        return None

    def _get_text(self, path: str, accept: str = "application/json") -> str:
        url = f"{self.base_url}{path}"
        headers = {"Accept": accept}
        token = self._get_token()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(url, headers=headers, method="GET")
        with urllib.request.urlopen(
            req,
            timeout=self.cfg.request_timeout_sec,
            context=self._ssl_ctx,
        ) as resp:
            return resp.read().decode("utf-8")

    def _get_json(self, path: str) -> Dict[str, Any]:
        return json.loads(self._get_text(path, accept="application/json"))

    def list_nodes(self) -> List[str]:
        """Return all node names in the cluster."""
        payload = self._get_json("/api/v1/nodes")
        names: List[str] = []
        for item in payload.get("items", []):
            name = item.get("metadata", {}).get("name")
            if name:
                names.append(str(name))
        return names

    def list_pods(self) -> List[Dict[str, Any]]:
        """Return raw Pod objects across all namespaces."""
        payload = self._get_json("/api/v1/pods")
        return list(payload.get("items", []))

    def get_node_stats_summary(self, node_name: str) -> Dict[str, Any]:
        """Fetch kubelet /stats/summary JSON via Kubernetes API node proxy."""
        return self._get_json(f"/api/v1/nodes/{node_name}/proxy/stats/summary")

    def get_node_metrics_resource(self, node_name: str) -> str:
        """Fetch kubelet /metrics/resource Prometheus text via Kubernetes API node proxy."""
        return self._get_text(
            f"/api/v1/nodes/{node_name}/proxy/metrics/resource",
            accept="text/plain",
        )

    def get_node_metrics_cadvisor(self, node_name: str) -> str:
        """Fetch kubelet /metrics/cadvisor Prometheus text via Kubernetes API node proxy."""
        return self._get_text(
            f"/api/v1/nodes/{node_name}/proxy/metrics/cadvisor",
            accept="text/plain",
        )
