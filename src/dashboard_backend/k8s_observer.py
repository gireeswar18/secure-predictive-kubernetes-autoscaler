"""Strictly read-only Kubernetes observation wrapper for the Control Dashboard.

Never exposes kubeconfig, service-account tokens, Secrets, or mutating verbs
(`apply`, `patch`, `delete`, `create`, `scale`, `label`, `exec`) to clients.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import re
import subprocess
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


ALLOWED_VERBS = frozenset({"get", "top", "logs"})
BLOCKED_RESOURCES = frozenset({"secret", "secrets", "serviceaccount", "serviceaccounts"})
RunnerFn = Callable[[Sequence[str], float], subprocess.CompletedProcess[str]]


def _default_runner(cmd: Sequence[str], timeout_sec: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(cmd),
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )


def parse_cpu_millicores(raw: str) -> Optional[float]:
    """Parse Kubernetes CPU string (`278m`, `1`, `250000n`) into millicores."""
    s = str(raw or "").strip()
    if not s or s == "<none>":
        return None
    if s.endswith("m"):
        return round(float(s[:-1]), 2)
    if s.endswith("n"):
        return round(float(s[:-1]) / 1_000_000.0, 2)
    return round(float(s) * 1000.0, 2)


def parse_memory_mib(raw: str) -> Optional[float]:
    """Parse Kubernetes memory string (`256Mi`, `1Gi`, `512Ki`) into MiB."""
    s = str(raw or "").strip()
    if not s or s == "<none>":
        return None
    m = re.match(r"^([0-9.]+)([KMGTP]i?)?$", s)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2) or ""
    factors = {
        "": 1.0 / (1024.0 * 1024.0),
        "Ki": 1.0 / 1024.0,
        "Mi": 1.0,
        "Gi": 1024.0,
        "Ti": 1024.0 * 1024.0,
        "K": 1000.0 / (1024.0 * 1024.0),
        "M": 1_000_000.0 / (1024.0 * 1024.0),
        "G": 1_000_000_000.0 / (1024.0 * 1024.0),
    }
    factor = factors.get(unit)
    return round(val * factor, 2) if factor is not None else None


class ReadOnlyK8sObserver:
    """Queries Kubernetes cluster metadata, pods, endpoints, events, and logs read-only."""

    def __init__(
        self,
        kubectl_bin: str = "kubectl",
        timeout_sec: float = 8.0,
        runner_fn: Optional[RunnerFn] = None,
    ) -> None:
        self.kubectl_bin = kubectl_bin
        self.timeout_sec = timeout_sec
        self._runner = runner_fn or _default_runner

    def _run_ro(self, args: Sequence[str]) -> Tuple[bool, str, str]:
        if not args or args[0] not in ALLOWED_VERBS:
            raise PermissionError(f"Blocked non-read-only kubectl verb: {args[:1]!r}")
        for tok in args:
            lowered = str(tok).lower().split("/", 1)[0]
            if lowered in BLOCKED_RESOURCES:
                raise PermissionError(f"Access to sensitive resource '{lowered}' is forbidden")

        cmd = [self.kubectl_bin, *args]
        try:
            proc = self._runner(cmd, self.timeout_sec)
        except subprocess.TimeoutExpired:
            return False, "", f"kubectl timed out after {self.timeout_sec}s"
        except OSError as exc:
            return False, "", str(exc)

        if proc.returncode != 0:
            return False, proc.stdout or "", (proc.stderr or proc.stdout or "kubectl error").strip()
        return True, proc.stdout or "", ""

    def _get_json(self, args: Sequence[str]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        ok, out, err = self._run_ro(["get", *args, "-o", "json"])
        if not ok:
            return None, err
        try:
            return json.loads(out), None
        except json.JSONDecodeError as exc:
            return None, f"Invalid JSON from kubectl: {exc}"

    def cluster_connectivity(self) -> Dict[str, Any]:
        ns_data, err = self._get_json(["namespaces"])
        if err or ns_data is None:
            return {"connected": False, "error": err or "unavailable", "namespaces": []}
        names = [
            str((item.get("metadata") or {}).get("name") or "")
            for item in ns_data.get("items", [])
        ]
        return {"connected": True, "error": None, "namespaces": names}

    def get_pod_metrics(self, namespace: str) -> Dict[str, Dict[str, Any]]:
        ok, out, _ = self._run_ro(["top", "pods", "-n", namespace, "--no-headers"])
        result: Dict[str, Dict[str, Any]] = {}
        if not ok:
            return result
        for line in out.splitlines():
            parts = line.split()
            if len(parts) >= 3:
                result[parts[0]] = {
                    "cpu_raw": parts[1],
                    "cpu_millicores": parse_cpu_millicores(parts[1]),
                    "memory_raw": parts[2],
                    "memory_mib": parse_memory_mib(parts[2]),
                }
        return result

    def get_node_metrics(self) -> Optional[Dict[str, Any]]:
        ok, out, err = self._run_ro(["top", "nodes", "--no-headers"])
        if not ok:
            return {"available": False, "error": err, "nodes": []}
        nodes: List[Dict[str, Any]] = []
        for line in out.splitlines():
            parts = line.split()
            if len(parts) >= 5:
                nodes.append(
                    {
                        "name": parts[0],
                        "cpu_cores_raw": parts[1],
                        "cpu_millicores": parse_cpu_millicores(parts[1]),
                        "cpu_percent": float(parts[2].rstrip("%")) if parts[2].endswith("%") else None,
                        "memory_raw": parts[3],
                        "memory_mib": parse_memory_mib(parts[3]),
                        "memory_percent": float(parts[4].rstrip("%")) if parts[4].endswith("%") else None,
                    }
                )
        return {"available": True, "error": None, "nodes": nodes}

    def get_namespace_workloads(self, namespace: str) -> Dict[str, Any]:
        with ThreadPoolExecutor(max_workers=5) as pool:
            f_deps = pool.submit(self._get_json, ["deployments", "-n", namespace])
            f_pods = pool.submit(self._get_json, ["pods", "-n", namespace])
            f_svcs = pool.submit(self._get_json, ["services", "-n", namespace])
            f_eps = pool.submit(self._get_json, ["endpointslices", "-n", namespace])
            f_top = pool.submit(self.get_pod_metrics, namespace)
            deps_json, dep_err = f_deps.result()
            pods_json, pod_err = f_pods.result()
            svcs_json, svc_err = f_svcs.result()
            eps_json, ep_err = f_eps.result()
            top_map = f_top.result()

        if dep_err and pod_err:
            return {"available": False, "error": dep_err or pod_err, "deployments": [], "pods": []}

        deployments: List[Dict[str, Any]] = []
        for d in (deps_json or {}).get("items", []):
            meta = d.get("metadata") or {}
            spec = d.get("spec") or {}
            status = d.get("status") or {}
            containers = ((spec.get("template") or {}).get("spec") or {}).get("containers") or []
            res = (containers[0].get("resources") or {}) if containers else {}
            deployments.append(
                {
                    "name": meta.get("name"),
                    "namespace": meta.get("namespace"),
                    "labels": meta.get("labels") or {},
                    "spec_replicas": int(spec.get("replicas") or 0),
                    "ready_replicas": int(status.get("readyReplicas") or 0),
                    "available_replicas": int(status.get("availableReplicas") or 0),
                    "updated_replicas": int(status.get("updatedReplicas") or 0),
                    "requests": res.get("requests") or {},
                    "limits": res.get("limits") or {},
                    "image": containers[0].get("image") if containers else None,
                }
            )

        # Map endpoint membership per service and pod IP/name
        serving_by_service: Dict[str, List[Dict[str, Any]]] = {}
        pod_endpoints: Dict[str, List[str]] = {}
        for es in (eps_json or {}).get("items", []):
            es_meta = es.get("metadata") or {}
            svc_name = str((es_meta.get("labels") or {}).get("kubernetes.io/service-name") or "")
            eps_list = serving_by_service.setdefault(svc_name, [])
            for ep in es.get("endpoints") or []:
                cond = ep.get("conditions") or {}
                ref = ep.get("targetRef") or {}
                pod_name = str(ref.get("name") or "")
                addrs = ep.get("addresses") or []
                is_serving = bool(cond.get("ready"))
                eps_list.append(
                    {
                        "pod_name": pod_name,
                        "addresses": addrs,
                        "ready": bool(cond.get("ready")),
                        "serving": bool(cond.get("serving", is_serving)),
                    }
                )
                if pod_name and svc_name:
                    pod_endpoints.setdefault(pod_name, []).append(svc_name)

        pods: List[Dict[str, Any]] = []
        for p in (pods_json or {}).get("items", []):
            meta = p.get("metadata") or {}
            status = p.get("status") or {}
            labels = {str(k): str(v) for k, v in (meta.get("labels") or {}).items()}
            cstats = status.get("containerStatuses") or []
            restarts = sum(int(cs.get("restartCount") or 0) for cs in cstats)
            ready = any(
                c.get("type") == "Ready" and str(c.get("status")) == "True"
                for c in (status.get("conditions") or [])
            )
            name = str(meta.get("name") or "")
            is_standby_pool = labels.get("standby-pool") == "standby-workload-primary"
            has_primary_traffic = labels.get("app") == "workload-primary"

            if is_standby_pool and has_primary_traffic:
                role = "standby_promoted"
            elif is_standby_pool:
                role = "standby_warm_inactive"
            elif has_primary_traffic:
                role = "primary_active"
            else:
                role = "workload_other"

            c_spec = ((p.get("spec") or {}).get("containers") or [{}])[0]
            res = c_spec.get("resources") or {}
            usage = top_map.get(name, {})

            pods.append(
                {
                    "name": name,
                    "namespace": namespace,
                    "role": role,
                    "phase": str(status.get("phase") or "Unknown"),
                    "ready": bool(ready),
                    "restarts": restarts,
                    "pod_ip": status.get("podIP"),
                    "node_name": (p.get("spec") or {}).get("nodeName"),
                    "labels": labels,
                    "requests": res.get("requests") or {},
                    "limits": res.get("limits") or {},
                    "usage": usage or None,
                    "service_memberships": sorted(set(pod_endpoints.get(name, []))),
                    "receives_primary_service_traffic": "workload-primary" in pod_endpoints.get(name, []),
                    "created_at": meta.get("creationTimestamp"),
                }
            )

        services: List[Dict[str, Any]] = []
        for s in (svcs_json or {}).get("items", []):
            meta = s.get("metadata") or {}
            spec = s.get("spec") or {}
            svc_name = str(meta.get("name") or "")
            services.append(
                {
                    "name": svc_name,
                    "type": spec.get("type"),
                    "cluster_ip": spec.get("clusterIP"),
                    "selector": spec.get("selector") or {},
                    "ports": spec.get("ports") or [],
                    "endpoints": serving_by_service.get(svc_name, []),
                }
            )

        return {
            "available": True,
            "error": dep_err or pod_err or svc_err or ep_err,
            "deployments": deployments,
            "pods": pods,
            "services": services,
        }

    def get_security_policies(self) -> Dict[str, Any]:
        with ThreadPoolExecutor(max_workers=3) as pool:
            f_np = pool.submit(self._get_json, ["networkpolicies", "-A"])
            f_vap = pool.submit(self._get_json, ["validatingadmissionpolicies"])
            f_role = pool.submit(self._get_json, ["roles", "-n", "lstm-experiments"])
            netpol_json, np_err = f_np.result()
            vap_json, vap_err = f_vap.result()
            roles_json, role_err = f_role.result()

        policies = [
            {
                "name": (np_item.get("metadata") or {}).get("name"),
                "namespace": (np_item.get("metadata") or {}).get("namespace"),
                "pod_selector": (np_item.get("spec") or {}).get("podSelector"),
                "policy_types": (np_item.get("spec") or {}).get("policyTypes") or [],
                "ingress": (np_item.get("spec") or {}).get("ingress") or [],
            }
            for np_item in (netpol_json or {}).get("items", [])
        ]
        vaps = [
            {
                "name": (v.get("metadata") or {}).get("name"),
                "validations_count": len((v.get("spec") or {}).get("validations") or []),
                "messages": [
                    val.get("message") for val in ((v.get("spec") or {}).get("validations") or [])
                ],
            }
            for v in (vap_json or {}).get("items", [])
        ]
        roles = [
            {
                "name": (r.get("metadata") or {}).get("name"),
                "rules": r.get("rules") or [],
            }
            for r in (roles_json or {}).get("items", [])
        ]
        return {
            "network_policies": policies,
            "validating_admission_policies": vaps,
            "roles_lstm_experiments": roles,
            "errors": [e for e in (np_err, vap_err, role_err) if e],
        }

    def get_events(self, namespaces: Sequence[str] = ("lstm-experiments", "project-system")) -> List[Dict[str, Any]]:
        events: List[Dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=max(1, len(namespaces))) as pool:
            results = list(pool.map(lambda ns: (ns, self._get_json(["events", "-n", ns])), namespaces))
        for ns, (data, err) in results:
            if err or not data:
                continue
            for item in data.get("items", []):
                meta = item.get("metadata") or {}
                involved = item.get("involvedObject") or {}
                ts = (
                    item.get("lastTimestamp")
                    or item.get("eventTime")
                    or meta.get("creationTimestamp")
                    or ""
                )
                ev_type = str(item.get("type") or "Normal")
                events.append(
                    {
                        "timestamp_iso": str(ts),
                        "source": f"k8s:{ns}",
                        "component": str((item.get("source") or {}).get("component") or "kubernetes"),
                        "event_type": str(item.get("reason") or "K8sEvent"),
                        "severity": "WARNING" if ev_type.lower() == "warning" else "INFO",
                        "description": (
                            f"[{involved.get('kind', 'Object')}/{involved.get('name', '?')}] "
                            f"{item.get('message', '')}"
                        ),
                        "outcome": ev_type.upper(),
                    }
                )
        return events

    def get_recent_pod_logs(
        self,
        namespace: str,
        deployment: str,
        tail: int = 25,
    ) -> Tuple[List[str], Optional[str]]:
        safe_tail = max(1, min(int(tail), 100))
        ok, out, err = self._run_ro(["logs", "-n", namespace, f"deploy/{deployment}", f"--tail={safe_tail}"])
        if not ok:
            return [], err
        return [ln for ln in out.splitlines() if ln.strip()], None
