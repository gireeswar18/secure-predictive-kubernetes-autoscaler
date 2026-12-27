"""Label- and readiness-based identification of active application pods."""

from __future__ import annotations

from typing import Any, Dict, List

from k8s_exporter.config import ExporterConfig


def is_pod_terminating(pod_obj: Dict[str, Any]) -> bool:
    """Return True if the Pod metadata carries a non-empty deletionTimestamp."""
    meta = pod_obj.get("metadata") or {}
    deletion_ts = meta.get("deletionTimestamp")
    return bool(deletion_ts and str(deletion_ts).strip())


def is_pod_ready(pod_obj: Dict[str, Any]) -> bool:
    """Return True iff the Pod is Running, Ready condition is True, and containers are ready."""
    status = pod_obj.get("status") or {}
    if status.get("phase") != "Running":
        return False

    conditions = status.get("conditions") or []
    ready_cond = False
    for cond in conditions:
        if isinstance(cond, dict) and cond.get("type") == "Ready":
            ready_cond = str(cond.get("status")) == "True"
            break
    if not ready_cond:
        return False

    container_statuses = status.get("containerStatuses") or []
    for cstat in container_statuses:
        if isinstance(cstat, dict) and cstat.get("ready") is False:
            return False

    return True


def is_standby_pod_labels(labels: Dict[str, str], cfg: ExporterConfig) -> bool:
    """Return True if labels identify the pod as part of a standby pool."""
    if cfg.standby_state_label_key and cfg.standby_state_label_key in labels:
        return True
    if cfg.standby_pool_label_key and cfg.standby_pool_label_key in labels:
        return True
    if (
        cfg.standby_role_label_key
        and cfg.standby_role_label_value
        and labels.get(cfg.standby_role_label_key) == cfg.standby_role_label_value
    ):
        return True
    return False


def is_active_workload_pod(pod_obj: Dict[str, Any], cfg: ExporterConfig) -> bool:
    """Return True if a Pod is an active, ready, non-terminating target application pod.

    Uses Kubernetes namespace, phase, deletionTimestamp, Ready condition, and pod labels
    (`app=workload-primary`, plus `standby-state=active` for standby-pool pods) rather
    than pod-name regex matching.
    """
    if not isinstance(pod_obj, dict):
        return False

    meta = pod_obj.get("metadata") or {}
    spec = pod_obj.get("spec") or {}
    status = pod_obj.get("status") or {}

    ns = str(meta.get("namespace") or "")
    pod_name = str(meta.get("name") or "")
    node_name = str(spec.get("nodeName") or "")
    if not ns or not pod_name or not node_name:
        return False

    if cfg.include_namespaces and ns not in cfg.include_namespaces:
        return False
    if ns in cfg.exclude_namespaces:
        return False

    if status.get("phase") != "Running":
        return False

    if cfg.exclude_terminating_pods and is_pod_terminating(pod_obj):
        return False

    if cfg.require_ready_pods and not is_pod_ready(pod_obj):
        return False

    raw_labels = meta.get("labels") or {}
    labels = {str(k): str(v) for k, v in raw_labels.items()}

    if cfg.target_app_label_key and cfg.target_app_label_value:
        if labels.get(cfg.target_app_label_key) != cfg.target_app_label_value:
            return False

    if is_standby_pod_labels(labels, cfg):
        if labels.get(cfg.standby_state_label_key) != cfg.standby_active_value:
            return False

    return True


def select_active_workload_pods(
    pods: List[Dict[str, Any]],
    cfg: ExporterConfig,
) -> List[Dict[str, Any]]:
    """Filter raw Kubernetes Pod objects to active eligible workload pods."""
    return [pod for pod in pods if is_active_workload_pod(pod, cfg)]


def classify_application_pod_states(
    pods: List[Dict[str, Any]],
    cfg: ExporterConfig,
) -> List[Dict[str, Any]]:
    """Classify non-terminating application pods in target namespaces by role and readiness.

    Distinguishes:
    - active_primary: app=workload-primary and not in standby pool
    - promoted_standby: standby-pool pod with standby-state=active
    - inactive_standby: standby-pool pod without standby-state=active
    - workload_secondary: app=workload-secondary
    """
    classified: List[Dict[str, Any]] = []
    for pod_obj in pods:
        if not isinstance(pod_obj, dict):
            continue
        meta = pod_obj.get("metadata") or {}
        ns = str(meta.get("namespace") or "")
        pod_name = str(meta.get("name") or "")
        if not ns or not pod_name:
            continue
        if cfg.include_namespaces and ns not in cfg.include_namespaces:
            continue
        if ns in cfg.exclude_namespaces:
            continue
        if cfg.exclude_terminating_pods and is_pod_terminating(pod_obj):
            continue

        raw_labels = meta.get("labels") or {}
        labels = {str(k): str(v) for k, v in raw_labels.items()}

        if is_standby_pod_labels(labels, cfg):
            if labels.get(cfg.standby_state_label_key) == cfg.standby_active_value:
                role = "promoted_standby"
            else:
                role = "inactive_standby"
        elif cfg.target_app_label_key and labels.get(cfg.target_app_label_key) == cfg.target_app_label_value:
            role = "active_primary"
        elif labels.get("app") == "workload-secondary":
            role = "workload_secondary"
        else:
            continue

        ready = is_pod_ready(pod_obj)
        classified.append(
            {
                "namespace": ns,
                "pod": pod_name,
                "role": role,
                "ready": "true" if ready else "false",
                "ready_val": 1 if ready else 0,
            }
        )

    classified.sort(key=lambda item: (item["namespace"], item["role"], item["pod"]))
    return classified
