"""Standby Pod lifecycle, readiness verification, and traffic-isolation manager."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import math
import subprocess
import time
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

from src.autoscaler.config import ScalingPolicyConfig, StandbyConfig


log = logging.getLogger("predictive-autoscaler-standby")


class StandbyManagerError(RuntimeError):
    """Raised when querying or managing standby Kubernetes resources fails."""


@dataclass(frozen=True)
class StandbyPodInfo:
    """Normalized readiness and label-isolation snapshot for a standby pod."""

    name: str
    phase: str
    ready: bool
    labels: Dict[str, str]
    pod_ip: Optional[str] = None

    def receives_primary_traffic(self, traffic_key: str, traffic_val: str) -> bool:
        return self.labels.get(traffic_key) == traffic_val


@dataclass(frozen=True)
class StandbyPoolStatus:
    """Current standby Deployment replica, readiness, and traffic isolation status."""

    namespace: str
    standby_deployment: str
    deployment_deployed: bool
    spec_replicas: int
    ready_replicas: int
    available_replicas: int
    active_traffic_pods: Tuple[str, ...]
    inactive_warm_pods: Tuple[str, ...]
    pods: Tuple[StandbyPodInfo, ...]
    lifecycle_state: str


@dataclass(frozen=True)
class StandbyPlan:
    """Dynamic standby capacity calculation based on demand and cluster resources."""

    required_standby_count: int
    desired_standby_count: int
    current_ready_inactive_standby: int
    current_active_standby: int
    max_feasible_by_resources: int
    standby_shortage: int
    available_cpu_cores: float
    available_mem_mib: float
    reason: str


def calculate_required_standby_count(
    *,
    current_active_replicas: int,
    required_active_replicas: int,
    ready_inactive_standby: int,
    current_active_standby: int,
    predicted_cpu_util_percent: float,
    policy_cfg: ScalingPolicyConfig,
    standby_cfg: StandbyConfig,
    available_cpu_cores: float,
    available_mem_mib: float,
) -> StandbyPlan:
    """Calculate required warm standby pods from demand, limits, and available cluster resources."""
    headroom_to_max = max(0, policy_cfg.max_replicas - required_active_replicas)
    if headroom_to_max == 0:
        desired = 0
        base_reason = "At max_replicas; zero additional standby capacity required."
    else:
        base_warm = max(0, standby_cfg.warm_replicas)
        if predicted_cpu_util_percent >= policy_cfg.scale_up_threshold_percent and headroom_to_max >= 2:
            # Keep warm standby ready for consecutive scale-ups without exceeding max_standby_replicas
            desired = min(standby_cfg.max_standby_replicas, headroom_to_max, max(base_warm, 1))
        else:
            desired = min(standby_cfg.max_standby_replicas, headroom_to_max, base_warm)
        base_reason = (
            f"Target standby={desired} (warm={base_warm}, headroom_to_max={headroom_to_max}, "
            f"pred_cpu={predicted_cpu_util_percent:.2f}%)."
        )

    per_cpu = max(0.01, float(policy_cfg.per_replica_cpu_request_cores))
    per_mem = max(1.0, float(policy_cfg.per_replica_mem_request_mib))
    max_by_cpu = int(math.floor(max(0.0, available_cpu_cores) / per_cpu))
    max_by_mem = int(math.floor(max(0.0, available_mem_mib) / per_mem))
    max_feasible = max(0, min(max_by_cpu, max_by_mem))

    required = min(desired, max_feasible)
    shortage = max(0, desired - required)
    if shortage > 0:
        reason = (
            f"{base_reason} Resource constraint: available=({available_cpu_cores:.2f}c, "
            f"{available_mem_mib:.1f}MiB) allows {max_feasible} standby pod(s); shortage={shortage}."
        )
    else:
        reason = f"{base_reason} Cluster resources sufficient (feasible={max_feasible})."

    return StandbyPlan(
        required_standby_count=required,
        desired_standby_count=desired,
        current_ready_inactive_standby=ready_inactive_standby,
        current_active_standby=current_active_standby,
        max_feasible_by_resources=max_feasible,
        standby_shortage=shortage,
        available_cpu_cores=round(max(0.0, available_cpu_cores), 4),
        available_mem_mib=round(max(0.0, available_mem_mib), 2),
        reason=reason,
    )


@dataclass(frozen=True)
class StandbyTransitionResult:
    """Audit record produced for every standby check, activation, or deactivation."""

    executed: bool
    dry_run: bool
    action: str
    status: str
    previous_state: str
    new_state: str
    namespace: str
    standby_deployment: str
    opa_allowed: Optional[bool]
    spec_replicas: int
    ready_replicas: int
    active_traffic_pods: int
    verified_ready: bool
    traffic_isolated: bool
    command_preview: str
    reason: str
    timestamp_iso: str


class StandbyLifecycleManager(Protocol):
    """Interface separating Standby Pod lifecycle from the Custom Autoscaler."""

    def get_standby_status(self) -> StandbyPoolStatus:
        ...

    def activate(
        self,
        desired_active_pods: int,
        opa_allowed: Optional[bool],
        opa_policy_status: str,
        dry_run: bool = True,
    ) -> StandbyTransitionResult:
        ...

    def deactivate(
        self,
        opa_allowed: Optional[bool],
        opa_policy_status: str,
        dry_run: bool = True,
        scale_to_warm: bool = False,
        target_active_pods: int = 0,
    ) -> StandbyTransitionResult:
        ...

    def coordinate(
        self,
        decision: str,
        current_replicas: int,
        recommended_replicas: int,
        opa_allowed: Optional[bool],
        opa_policy_status: str,
        dry_run: bool = True,
        desired_active_standby: Optional[int] = None,
    ) -> StandbyTransitionResult:
        ...


CommandRunner = Callable[[Sequence[str], float], subprocess.CompletedProcess[str]]


def _default_runner(cmd: Sequence[str], timeout_sec: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(cmd),
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class KubectlStandbyPodManager:
    """Manages warm standby pods using distinct pod labels until OPA-approved activation."""

    def __init__(
        self,
        cfg: Optional[StandbyConfig] = None,
        runner_fn: Optional[CommandRunner] = None,
        sleep_fn: Optional[Callable[[float], None]] = None,
    ) -> None:
        self.cfg = cfg or StandbyConfig()
        self._runner = runner_fn or _default_runner
        self._sleep = sleep_fn or time.sleep

    def _run_kubectl(self, args: Sequence[str], allow_not_found: bool = False) -> Tuple[int, str, str]:
        cmd = [self.cfg.kubectl_bin, *args]
        try:
            proc = self._runner(cmd, self.cfg.request_timeout_sec)
        except subprocess.TimeoutExpired as exc:
            raise StandbyManagerError(
                f"Kubernetes standby command timed out after {self.cfg.request_timeout_sec}s: {' '.join(cmd)}"
            ) from exc
        except OSError as exc:
            raise StandbyManagerError(f"Failed to invoke '{self.cfg.kubectl_bin}': {exc}") from exc

        stderr = (proc.stderr or "").strip()
        if proc.returncode != 0:
            if allow_not_found and "notfound" in stderr.lower().replace(" ", ""):
                return proc.returncode, proc.stdout, stderr
            raise StandbyManagerError(f"Kubernetes standby API error (exit {proc.returncode}): {stderr or proc.stdout}")
        return proc.returncode, proc.stdout, stderr

    @staticmethod
    def _is_pod_ready(pod_obj: Dict[str, Any]) -> bool:
        status = pod_obj.get("status") if isinstance(pod_obj.get("status"), dict) else {}
        if status.get("phase") != "Running":
            return False
        for cond in status.get("conditions") or []:
            if isinstance(cond, dict) and cond.get("type") == "Ready":
                return str(cond.get("status")) == "True"
        return False

    def _parse_pods(self, raw_json: str) -> List[StandbyPodInfo]:
        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            raise StandbyManagerError(f"Invalid JSON from standby pod query: {exc}") from exc
        items = parsed.get("items") if isinstance(parsed, dict) else None
        if not isinstance(items, list):
            return []

        pods: List[StandbyPodInfo] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            meta = item.get("metadata") or {}
            status = item.get("status") or {}
            labels = {str(k): str(v) for k, v in (meta.get("labels") or {}).items()}
            pods.append(
                StandbyPodInfo(
                    name=str(meta.get("name") or ""),
                    phase=str(status.get("phase") or "Unknown"),
                    ready=self._is_pod_ready(item),
                    labels=labels,
                    pod_ip=status.get("podIP"),
                )
            )
        return pods

    @staticmethod
    def _parse_cpu_cores(raw: Any) -> float:
        s = str(raw or "").strip()
        if not s:
            return 0.0
        if s.endswith("m"):
            return float(s[:-1]) / 1000.0
        return float(s)

    @staticmethod
    def _parse_mem_mib(raw: Any) -> float:
        s = str(raw or "").strip()
        if not s:
            return 0.0
        units = {
            "Ki": 1.0 / 1024.0,
            "Mi": 1.0,
            "Gi": 1024.0,
            "Ti": 1024.0 * 1024.0,
            "K": 1000.0 / (1024.0 * 1024.0),
            "M": 1000.0 * 1000.0 / (1024.0 * 1024.0),
            "G": 1000.0 * 1000.0 * 1000.0 / (1024.0 * 1024.0),
        }
        for suffix, mult in units.items():
            if s.endswith(suffix):
                return float(s[: -len(suffix)]) * mult
        return float(s) / (1024.0 * 1024.0)

    def get_available_cluster_resources(
        self,
        policy_cfg: ScalingPolicyConfig,
    ) -> Tuple[float, float]:
        """Estimate available node CPU (cores) and memory (MiB) within cluster budget."""
        cpu_budget = policy_cfg.node_allocatable_cpu_cores * policy_cfg.max_cluster_cpu_utilization_fraction
        mem_budget = policy_cfg.node_allocatable_mem_mib * policy_cfg.max_cluster_mem_utilization_fraction

        rc_nodes, nodes_out, _ = self._run_kubectl(["get", "nodes", "-o", "json"], allow_not_found=True)
        if rc_nodes == 0 and nodes_out.strip():
            try:
                nodes_data = json.loads(nodes_out)
                items = nodes_data.get("items") or []
                if items:
                    total_cpu = sum(
                        self._parse_cpu_cores((n.get("status") or {}).get("allocatable", {}).get("cpu"))
                        for n in items
                    )
                    total_mem = sum(
                        self._parse_mem_mib((n.get("status") or {}).get("allocatable", {}).get("memory"))
                        for n in items
                    )
                    if total_cpu > 0 and total_mem > 0:
                        cpu_budget = total_cpu * policy_cfg.max_cluster_cpu_utilization_fraction
                        mem_budget = total_mem * policy_cfg.max_cluster_mem_utilization_fraction
            except (json.JSONDecodeError, ValueError, TypeError):
                pass

        used_cpu = 0.0
        used_mem = 0.0
        rc_pods, pods_out, _ = self._run_kubectl(
            ["get", "pods", "-n", self.cfg.namespace, "-o", "json"],
            allow_not_found=True,
        )
        if rc_pods == 0 and pods_out.strip():
            try:
                pods_data = json.loads(pods_out)
                for p in pods_data.get("items") or []:
                    phase = (p.get("status") or {}).get("phase")
                    if phase in ("Succeeded", "Failed"):
                        continue
                    for c in (p.get("spec") or {}).get("containers") or []:
                        reqs = (c.get("resources") or {}).get("requests") or {}
                        used_cpu += self._parse_cpu_cores(reqs.get("cpu"))
                        used_mem += self._parse_mem_mib(reqs.get("memory"))
            except (json.JSONDecodeError, ValueError, TypeError):
                pass

        return max(0.0, cpu_budget - used_cpu), max(0.0, mem_budget - used_mem)

    def _verify_service_endpoints(
        self,
        expected_present: Sequence[str] = (),
        expected_absent: Sequence[str] = (),
    ) -> Tuple[bool, List[str]]:
        """Verify Service EndpointSlice membership for promoted/demoted/replenished pods."""
        try:
            rc, ep_out, _ = self._run_kubectl(
                [
                    "get",
                    "endpointslices",
                    "-n",
                    self.cfg.namespace,
                    "-l",
                    f"kubernetes.io/service-name={self.cfg.service_name}",
                    "-o",
                    "json",
                ],
                allow_not_found=True,
            )
        except StandbyManagerError:
            return True, []
        if rc != 0 or not ep_out.strip():
            return True, []
        try:
            parsed = json.loads(ep_out)
        except json.JSONDecodeError:
            return True, []
        items = parsed.get("items") if isinstance(parsed, dict) else None
        if not items:
            return True, []

        active_ep_pods: List[str] = []
        for es in items:
            for ep in es.get("endpoints") or []:
                cond = ep.get("conditions") or {}
                if cond.get("ready") is False:
                    continue
                target = ep.get("targetRef") or {}
                pname = str(target.get("name") or "")
                if pname:
                    active_ep_pods.append(pname)

        ep_set = set(active_ep_pods)
        present_ok = all(p in ep_set for p in expected_present)
        absent_ok = all(p not in ep_set for p in expected_absent)
        return (present_ok and absent_ok), active_ep_pods

    def get_standby_status(self) -> StandbyPoolStatus:
        """Read standby Deployment replicas and Pod readiness + label-isolation state (read-only)."""
        rc, dep_out, _ = self._run_kubectl(
            [
                "get",
                "deployment",
                self.cfg.standby_deployment_name,
                "-n",
                self.cfg.namespace,
                "-o",
                "json",
            ],
            allow_not_found=True,
        )
        if rc != 0:
            return StandbyPoolStatus(
                namespace=self.cfg.namespace,
                standby_deployment=self.cfg.standby_deployment_name,
                deployment_deployed=False,
                spec_replicas=0,
                ready_replicas=0,
                available_replicas=0,
                active_traffic_pods=(),
                inactive_warm_pods=(),
                pods=(),
                lifecycle_state="NOT_DEPLOYED",
            )

        try:
            dep_obj = json.loads(dep_out)
        except json.JSONDecodeError as exc:
            raise StandbyManagerError(f"Invalid standby Deployment JSON: {exc}") from exc

        spec = dep_obj.get("spec") if isinstance(dep_obj, dict) else None
        status = dep_obj.get("status") if isinstance(dep_obj, dict) else {}
        if not isinstance(spec, dict) or spec.get("replicas") is None:
            raise StandbyManagerError("Malformed standby Deployment JSON: missing spec.replicas")

        selector = f"{self.cfg.standby_pool_label_key}={self.cfg.standby_pool_label_value}"
        _, pods_out, _ = self._run_kubectl(
            ["get", "pods", "-n", self.cfg.namespace, "-l", selector, "-o", "json"]
        )
        pods = tuple(self._parse_pods(pods_out))
        active = tuple(
            p.name for p in pods if p.receives_primary_traffic(self.cfg.traffic_label_key, self.cfg.traffic_label_value)
        )
        inactive = tuple(p.name for p in pods if p.name not in active)

        spec_r = int(spec["replicas"])
        ready_r = int((status or {}).get("readyReplicas") or sum(1 for p in pods if p.ready))
        avail_r = int((status or {}).get("availableReplicas") or ready_r)

        if active and not inactive:
            lifecycle_state = "ACTIVE"
        elif active and inactive:
            lifecycle_state = "PARTIALLY_ACTIVE"
        elif spec_r == 0 and not pods:
            lifecycle_state = "SCALED_ZERO"
        else:
            lifecycle_state = "INACTIVE_WARM"

        return StandbyPoolStatus(
            namespace=self.cfg.namespace,
            standby_deployment=self.cfg.standby_deployment_name,
            deployment_deployed=True,
            spec_replicas=spec_r,
            ready_replicas=ready_r,
            available_replicas=avail_r,
            active_traffic_pods=active,
            inactive_warm_pods=inactive,
            pods=pods,
            lifecycle_state=lifecycle_state,
        )

    @staticmethod
    def _opa_is_allow(opa_allowed: Optional[bool], opa_policy_status: str) -> bool:
        return opa_allowed is True and opa_policy_status == "OPA_ALLOW"

    def _build_scale_preview(self, replicas: int) -> str:
        body = json.dumps({"spec": {"replicas": int(replicas)}})
        return (
            f"{self.cfg.kubectl_bin} patch deployment {self.cfg.standby_deployment_name} "
            f"-n {self.cfg.namespace} --subresource=scale --type=merge -p {body}"
        )

    def _wait_until_ready(self, needed_pods: int) -> StandbyPoolStatus:
        attempts = max(1, int(self.cfg.readiness_attempts))
        latest = self.get_standby_status()
        for attempt in range(attempts):
            ready_count = sum(1 for p in latest.pods if p.ready)
            if latest.deployment_deployed and ready_count >= needed_pods:
                return latest
            if attempt < attempts - 1:
                self._sleep(self.cfg.readiness_poll_interval_sec)
                latest = self.get_standby_status()
        return latest

    def activate(
        self,
        desired_active_pods: int,
        opa_allowed: Optional[bool],
        opa_policy_status: str,
        dry_run: bool = True,
    ) -> StandbyTransitionResult:
        """Activate ready standby pods into the primary Service ONLY after OPA ALLOW."""
        ts_iso = _utc_now_iso()
        if not self._opa_is_allow(opa_allowed, opa_policy_status):
            msg = f"Standby activation blocked: OPA did not return ALLOW (status={opa_policy_status})."
            log.warning("ts=%s | action=BLOCKED | reason=%s", ts_iso, msg)
            return StandbyTransitionResult(
                executed=False,
                dry_run=dry_run,
                action="STANDBY_BLOCKED_OPA",
                status="BLOCKED_OPA",
                previous_state="UNKNOWN",
                new_state="INACTIVE_ISOLATED",
                namespace=self.cfg.namespace,
                standby_deployment=self.cfg.standby_deployment_name,
                opa_allowed=opa_allowed,
                spec_replicas=0,
                ready_replicas=0,
                active_traffic_pods=0,
                verified_ready=False,
                traffic_isolated=True,
                command_preview="none (blocked by OPA gate)",
                reason=msg,
                timestamp_iso=ts_iso,
            )

        if desired_active_pods < 1 or desired_active_pods > self.cfg.max_standby_replicas:
            raise ValueError(
                f"desired_active_pods ({desired_active_pods}) must be in [1, {self.cfg.max_standby_replicas}]."
            )

        pool = self.get_standby_status()
        prev_state = pool.lifecycle_state
        scale_cmd = self._build_scale_preview(max(pool.spec_replicas, desired_active_pods))
        pod_targets = (
            list(pool.pods[:desired_active_pods])
            if pool.pods
            else [StandbyPodInfo(f"{self.cfg.standby_deployment_name}-<pod>", "Pending", False, {})]
        )
        label_cmds = [
            (
                f"{self.cfg.kubectl_bin} label pod {p.name} -n {self.cfg.namespace} "
                f"{self.cfg.traffic_label_key}={self.cfg.traffic_label_value} "
                f"{self.cfg.state_label_key}=active --overwrite"
            )
            for p in pod_targets
        ]
        preview = f"{scale_cmd} ; " + " ; ".join(label_cmds)

        if dry_run:
            ready_ok = sum(1 for p in pool.pods if p.ready) >= desired_active_pods
            reason = (
                f"Dry-run standby activation planned after OPA_ALLOW: scale {self.cfg.standby_deployment_name} "
                f"to >= {desired_active_pods} replicas, verify /healthz readiness, then promote "
                f"'{self.cfg.traffic_label_key}={self.cfg.traffic_label_value}' on {desired_active_pods} pod(s)."
            )
            log.info(
                "ts=%s | transition=%s->DRY_RUN_ACTIVE_PLANNED | desired_active=%d | ready=%d | cmd=%s",
                ts_iso,
                prev_state,
                desired_active_pods,
                pool.ready_replicas,
                preview,
            )
            return StandbyTransitionResult(
                executed=False,
                dry_run=True,
                action="DRY_RUN_STANDBY_ACTIVATE",
                status="DRY_RUN_ACTIVATION_PLANNED",
                previous_state=prev_state,
                new_state="DRY_RUN_ACTIVE_PLANNED",
                namespace=self.cfg.namespace,
                standby_deployment=self.cfg.standby_deployment_name,
                opa_allowed=True,
                spec_replicas=pool.spec_replicas,
                ready_replicas=pool.ready_replicas,
                active_traffic_pods=len(pool.active_traffic_pods),
                verified_ready=ready_ok,
                traffic_isolated=(len(pool.active_traffic_pods) == 0),
                command_preview=preview,
                reason=reason,
                timestamp_iso=ts_iso,
            )

        if not pool.deployment_deployed:
            raise StandbyManagerError(
                f"Standby Deployment {self.cfg.namespace}/{self.cfg.standby_deployment_name} is not deployed."
            )

        if pool.spec_replicas < desired_active_pods:
            patch_body = json.dumps({"spec": {"replicas": int(desired_active_pods)}})
            self._run_kubectl(
                [
                    "patch",
                    "deployment",
                    self.cfg.standby_deployment_name,
                    "-n",
                    self.cfg.namespace,
                    "--subresource=scale",
                    "--type=merge",
                    "-p",
                    patch_body,
                ]
            )

        verified_pool = self._wait_until_ready(desired_active_pods)
        ready_pods = [p for p in verified_pool.pods if p.ready]
        if len(ready_pods) < desired_active_pods:
            wait_msg = (
                f"Standby activation held: only {len(ready_pods)}/{desired_active_pods} standby pods passed "
                f"/healthz readiness; keeping traffic isolated."
            )
            log.warning("ts=%s | status=ACTIVATION_WAITING_READY | %s", ts_iso, wait_msg)
            return StandbyTransitionResult(
                executed=False,
                dry_run=False,
                action="STANDBY_ACTIVATE_DEFERRED",
                status="ACTIVATION_WAITING_READY",
                previous_state=prev_state,
                new_state=verified_pool.lifecycle_state,
                namespace=self.cfg.namespace,
                standby_deployment=self.cfg.standby_deployment_name,
                opa_allowed=True,
                spec_replicas=verified_pool.spec_replicas,
                ready_replicas=len(ready_pods),
                active_traffic_pods=len(verified_pool.active_traffic_pods),
                verified_ready=False,
                traffic_isolated=(len(verified_pool.active_traffic_pods) == 0),
                command_preview=preview,
                reason=wait_msg,
                timestamp_iso=ts_iso,
            )

        already_active = [
            p
            for p in ready_pods
            if p.receives_primary_traffic(self.cfg.traffic_label_key, self.cfg.traffic_label_value)
        ]
        inactive_ready = [p for p in ready_pods if p not in already_active]
        needed_to_promote = max(0, desired_active_pods - len(already_active))

        promoted_cmds: List[str] = []
        for pod in inactive_ready[:needed_to_promote]:
            args = [
                "label",
                "pod",
                pod.name,
                "-n",
                self.cfg.namespace,
                f"{self.cfg.traffic_label_key}={self.cfg.traffic_label_value}",
                f"{self.cfg.state_label_key}=active",
                "--overwrite",
            ]
            self._run_kubectl(args)
            promoted_cmds.append(f"{self.cfg.kubectl_bin} {' '.join(args)}")

        after_pool = self.get_standby_status()
        active_count = len(after_pool.active_traffic_pods)
        promoted_names = list(after_pool.active_traffic_pods)
        inactive_names = list(after_pool.inactive_warm_pods)
        ep_ok, _ = self._verify_service_endpoints(
            expected_present=promoted_names,
            expected_absent=inactive_names,
        )
        log.info(
            "ts=%s | transition=%s->%s | active_traffic_pods=%d | ready=%d | endpoints_verified=%s",
            ts_iso,
            prev_state,
            after_pool.lifecycle_state,
            active_count,
            after_pool.ready_replicas,
            ep_ok,
        )
        return StandbyTransitionResult(
            executed=True,
            dry_run=False,
            action="STANDBY_ACTIVATE",
            status="ACTIVE" if (active_count >= desired_active_pods and ep_ok) else "PARTIALLY_ACTIVE",
            previous_state=prev_state,
            new_state=after_pool.lifecycle_state,
            namespace=self.cfg.namespace,
            standby_deployment=self.cfg.standby_deployment_name,
            opa_allowed=True,
            spec_replicas=after_pool.spec_replicas,
            ready_replicas=after_pool.ready_replicas,
            active_traffic_pods=active_count,
            verified_ready=True,
            traffic_isolated=(active_count == 0),
            command_preview=" ; ".join(promoted_cmds),
            reason=(
                f"Activated {active_count} ready standby pod(s) into Service/{self.cfg.service_name} "
                f"via label '{self.cfg.traffic_label_key}={self.cfg.traffic_label_value}' "
                f"(endpoints_verified={ep_ok})."
            ),
            timestamp_iso=ts_iso,
        )

    def deactivate(
        self,
        opa_allowed: Optional[bool],
        opa_policy_status: str,
        dry_run: bool = True,
        scale_to_warm: bool = False,
        target_active_pods: int = 0,
    ) -> StandbyTransitionResult:
        """Safely isolate active standby pods from Service traffic (and optionally return to warm pool)."""
        ts_iso = _utc_now_iso()
        if not self._opa_is_allow(opa_allowed, opa_policy_status):
            msg = f"Standby deactivation blocked: OPA did not return ALLOW (status={opa_policy_status})."
            log.warning("ts=%s | action=BLOCKED | reason=%s", ts_iso, msg)
            return StandbyTransitionResult(
                executed=False,
                dry_run=dry_run,
                action="STANDBY_BLOCKED_OPA",
                status="BLOCKED_OPA",
                previous_state="UNKNOWN",
                new_state="UNKNOWN",
                namespace=self.cfg.namespace,
                standby_deployment=self.cfg.standby_deployment_name,
                opa_allowed=opa_allowed,
                spec_replicas=0,
                ready_replicas=0,
                active_traffic_pods=0,
                verified_ready=False,
                traffic_isolated=True,
                command_preview="none (blocked by OPA gate)",
                reason=msg,
                timestamp_iso=ts_iso,
            )

        pool = self.get_standby_status()
        prev_state = pool.lifecycle_state
        demote_count = max(0, len(pool.active_traffic_pods) - max(0, target_active_pods))
        to_demote = list(pool.active_traffic_pods[:demote_count]) if demote_count > 0 else []
        preview_names = to_demote or [f"{self.cfg.standby_deployment_name}-<active-pod>"]
        demote_cmds = [
            (
                f"{self.cfg.kubectl_bin} label pod {name} -n {self.cfg.namespace} "
                f"{self.cfg.traffic_label_key}- {self.cfg.state_label_key}=inactive --overwrite"
            )
            for name in preview_names
        ]
        if scale_to_warm:
            demote_cmds.append(self._build_scale_preview(self.cfg.warm_replicas))
        preview = " ; ".join(demote_cmds)

        if dry_run:
            reason = (
                f"Dry-run standby deactivation planned after OPA_ALLOW: strip '{self.cfg.traffic_label_key}' "
                f"label and set '{self.cfg.state_label_key}=inactive' to isolate standby pod(s) from "
                f"Service/{self.cfg.service_name}."
            )
            log.info(
                "ts=%s | transition=%s->DRY_RUN_INACTIVE_PLANNED | active_pods=%d | cmd=%s",
                ts_iso,
                prev_state,
                len(pool.active_traffic_pods),
                preview,
            )
            return StandbyTransitionResult(
                executed=False,
                dry_run=True,
                action="DRY_RUN_STANDBY_DEACTIVATE",
                status="DRY_RUN_DEACTIVATION_PLANNED",
                previous_state=prev_state,
                new_state="DRY_RUN_INACTIVE_PLANNED",
                namespace=self.cfg.namespace,
                standby_deployment=self.cfg.standby_deployment_name,
                opa_allowed=True,
                spec_replicas=pool.spec_replicas,
                ready_replicas=pool.ready_replicas,
                active_traffic_pods=len(pool.active_traffic_pods),
                verified_ready=(pool.ready_replicas >= self.cfg.warm_replicas),
                traffic_isolated=(len(pool.active_traffic_pods) == 0),
                command_preview=preview,
                reason=reason,
                timestamp_iso=ts_iso,
            )

        if not to_demote and (not scale_to_warm or pool.spec_replicas == self.cfg.warm_replicas):
            return StandbyTransitionResult(
                executed=False,
                dry_run=False,
                action="STANDBY_NOOP",
                status="INACTIVE",
                previous_state=prev_state,
                new_state=prev_state,
                namespace=self.cfg.namespace,
                standby_deployment=self.cfg.standby_deployment_name,
                opa_allowed=True,
                spec_replicas=pool.spec_replicas,
                ready_replicas=pool.ready_replicas,
                active_traffic_pods=len(pool.active_traffic_pods),
                verified_ready=(pool.ready_replicas >= self.cfg.warm_replicas),
                traffic_isolated=(len(pool.active_traffic_pods) == 0),
                command_preview="none (already at target standby isolation)",
                reason="Standby pods are already isolated from normal Service traffic.",
                timestamp_iso=ts_iso,
            )

        # Strip Service traffic selector label FIRST so Endpoints stop routing before scaling changes.
        for name in to_demote:
            self._run_kubectl(
                [
                    "label",
                    "pod",
                    name,
                    "-n",
                    self.cfg.namespace,
                    f"{self.cfg.traffic_label_key}-",
                    f"{self.cfg.state_label_key}=inactive",
                    "--overwrite",
                ]
            )

        if scale_to_warm and pool.spec_replicas != self.cfg.warm_replicas:
            patch_body = json.dumps({"spec": {"replicas": int(self.cfg.warm_replicas)}})
            self._run_kubectl(
                [
                    "patch",
                    "deployment",
                    self.cfg.standby_deployment_name,
                    "-n",
                    self.cfg.namespace,
                    "--subresource=scale",
                    "--type=merge",
                    "-p",
                    patch_body,
                ]
            )

        after_pool = self.get_standby_status()
        isolated = len(after_pool.active_traffic_pods) == 0
        ep_ok, _ = self._verify_service_endpoints(expected_absent=to_demote)
        log.info(
            "ts=%s | transition=%s->%s | active_traffic_pods=%d | traffic_isolated=%s | endpoints_verified=%s",
            ts_iso,
            prev_state,
            after_pool.lifecycle_state,
            len(after_pool.active_traffic_pods),
            isolated,
            ep_ok,
        )
        return StandbyTransitionResult(
            executed=True,
            dry_run=False,
            action="STANDBY_DEACTIVATE",
            status="INACTIVE" if (isolated and ep_ok) else "DEACTIVATION_INCOMPLETE",
            previous_state=prev_state,
            new_state=after_pool.lifecycle_state,
            namespace=self.cfg.namespace,
            standby_deployment=self.cfg.standby_deployment_name,
            opa_allowed=True,
            spec_replicas=after_pool.spec_replicas,
            ready_replicas=after_pool.ready_replicas,
            active_traffic_pods=len(after_pool.active_traffic_pods),
            verified_ready=(after_pool.ready_replicas >= self.cfg.warm_replicas),
            traffic_isolated=isolated,
            command_preview=preview,
            reason=(
                f"Isolated standby pods from Service/{self.cfg.service_name}; "
                f"remaining active_traffic_pods={len(after_pool.active_traffic_pods)} (endpoints_verified={ep_ok})."
            ),
            timestamp_iso=ts_iso,
        )

    def replenish(
        self,
        *,
        required_inactive_standby: int,
        opa_allowed: Optional[bool],
        opa_policy_status: str,
        dry_run: bool = True,
    ) -> StandbyTransitionResult:
        """Maintain or replenish inactive warm standby capacity without exposing new pods to traffic."""
        ts_iso = _utc_now_iso()
        if not self._opa_is_allow(opa_allowed, opa_policy_status):
            msg = f"Standby replenishment blocked: OPA did not return ALLOW (status={opa_policy_status})."
            return StandbyTransitionResult(
                executed=False,
                dry_run=dry_run,
                action="STANDBY_REPLENISH_BLOCKED_OPA",
                status="BLOCKED_OPA",
                previous_state="UNKNOWN",
                new_state="UNKNOWN",
                namespace=self.cfg.namespace,
                standby_deployment=self.cfg.standby_deployment_name,
                opa_allowed=opa_allowed,
                spec_replicas=0,
                ready_replicas=0,
                active_traffic_pods=0,
                verified_ready=False,
                traffic_isolated=True,
                command_preview="none (blocked by OPA gate)",
                reason=msg,
                timestamp_iso=ts_iso,
            )

        pool = self.get_standby_status()
        if not pool.deployment_deployed:
            return StandbyTransitionResult(
                executed=False,
                dry_run=dry_run,
                action="STANDBY_REPLENISH_SKIPPED",
                status="NOT_DEPLOYED",
                previous_state=pool.lifecycle_state,
                new_state=pool.lifecycle_state,
                namespace=self.cfg.namespace,
                standby_deployment=self.cfg.standby_deployment_name,
                opa_allowed=True,
                spec_replicas=0,
                ready_replicas=0,
                active_traffic_pods=0,
                verified_ready=False,
                traffic_isolated=True,
                command_preview="none (standby Deployment not deployed)",
                reason="Standby Deployment not deployed; skipping replenishment.",
                timestamp_iso=ts_iso,
            )

        active_now = len(pool.active_traffic_pods)
        inactive_ready = sum(
            1 for p in pool.pods if p.name in pool.inactive_warm_pods and p.ready
        )
        bounded_req = max(0, min(int(required_inactive_standby), self.cfg.max_standby_replicas))
        target_spec = active_now + bounded_req
        preview = self._build_scale_preview(target_spec)

        if pool.spec_replicas == target_spec and inactive_ready >= bounded_req:
            return StandbyTransitionResult(
                executed=False,
                dry_run=dry_run,
                action="DRY_RUN_STANDBY_REPLENISH_NOOP" if dry_run else "STANDBY_REPLENISH_NOOP",
                status="REPLENISHED",
                previous_state=pool.lifecycle_state,
                new_state=pool.lifecycle_state,
                namespace=self.cfg.namespace,
                standby_deployment=self.cfg.standby_deployment_name,
                opa_allowed=True,
                spec_replicas=pool.spec_replicas,
                ready_replicas=pool.ready_replicas,
                active_traffic_pods=active_now,
                verified_ready=True,
                traffic_isolated=(active_now == 0),
                command_preview="none (standby pool already at required capacity)",
                reason=(
                    f"Standby pool already has {inactive_ready} ready inactive pod(s) "
                    f"(required={bounded_req}, spec={pool.spec_replicas})."
                ),
                timestamp_iso=ts_iso,
            )

        if dry_run:
            return StandbyTransitionResult(
                executed=False,
                dry_run=True,
                action="DRY_RUN_STANDBY_REPLENISH",
                status="DRY_RUN_REPLENISH_PLANNED",
                previous_state=pool.lifecycle_state,
                new_state=pool.lifecycle_state,
                namespace=self.cfg.namespace,
                standby_deployment=self.cfg.standby_deployment_name,
                opa_allowed=True,
                spec_replicas=pool.spec_replicas,
                ready_replicas=pool.ready_replicas,
                active_traffic_pods=active_now,
                verified_ready=True,
                traffic_isolated=(active_now == 0),
                command_preview=preview,
                reason=(
                    f"Dry-run standby replenishment planned: scale {self.cfg.standby_deployment_name} "
                    f"from {pool.spec_replicas} to {target_spec} (active={active_now}, required_inactive={bounded_req})."
                ),
                timestamp_iso=ts_iso,
            )

        patch_body = json.dumps({"spec": {"replicas": int(target_spec)}})
        self._run_kubectl(
            [
                "patch",
                "deployment",
                self.cfg.standby_deployment_name,
                "-n",
                self.cfg.namespace,
                "--subresource=scale",
                "--type=merge",
                "-p",
                patch_body,
            ]
        )

        verified_pool = self._wait_until_ready(target_spec)
        inactive_after = sum(
            1 for p in verified_pool.pods if p.name in verified_pool.inactive_warm_pods and p.ready
        )
        ep_ok, _ = self._verify_service_endpoints(
            expected_present=list(verified_pool.active_traffic_pods),
            expected_absent=list(verified_pool.inactive_warm_pods),
        )
        ready_ok = inactive_after >= bounded_req
        status = "REPLENISHED" if (ready_ok and ep_ok) else "REPLENISH_WAITING_READY"
        return StandbyTransitionResult(
            executed=True,
            dry_run=False,
            action="STANDBY_REPLENISH",
            status=status,
            previous_state=pool.lifecycle_state,
            new_state=verified_pool.lifecycle_state,
            namespace=self.cfg.namespace,
            standby_deployment=self.cfg.standby_deployment_name,
            opa_allowed=True,
            spec_replicas=verified_pool.spec_replicas,
            ready_replicas=verified_pool.ready_replicas,
            active_traffic_pods=len(verified_pool.active_traffic_pods),
            verified_ready=ready_ok,
            traffic_isolated=(len(verified_pool.active_traffic_pods) == 0),
            command_preview=preview,
            reason=(
                f"Replenished {self.cfg.standby_deployment_name} to spec={target_spec}; "
                f"ready_inactive={inactive_after}/{bounded_req}, endpoints_isolated={ep_ok}."
            ),
            timestamp_iso=ts_iso,
        )

    def coordinate(
        self,
        decision: str,
        current_replicas: int,
        recommended_replicas: int,
        opa_allowed: Optional[bool],
        opa_policy_status: str,
        dry_run: bool = True,
        desired_active_standby: Optional[int] = None,
    ) -> StandbyTransitionResult:
        """Coordinate standby lifecycle cleanly from an OPA-validated scaling decision."""
        ts_iso = _utc_now_iso()
        if not self._opa_is_allow(opa_allowed, opa_policy_status):
            return self.activate(1, opa_allowed, opa_policy_status, dry_run=dry_run)

        if desired_active_standby is not None:
            pool = self.get_standby_status()
            active_now = len(pool.active_traffic_pods)
            if desired_active_standby > active_now:
                return self.activate(
                    desired_active_pods=desired_active_standby,
                    opa_allowed=opa_allowed,
                    opa_policy_status=opa_policy_status,
                    dry_run=dry_run,
                )
            if desired_active_standby < active_now:
                return self.deactivate(
                    opa_allowed=opa_allowed,
                    opa_policy_status=opa_policy_status,
                    dry_run=dry_run,
                    scale_to_warm=False,
                    target_active_pods=desired_active_standby,
                )
            action = "DRY_RUN_STANDBY_HOLD" if dry_run else "STANDBY_HOLD"
            status = f"STANDBY_HOLD_{pool.lifecycle_state}"
            return StandbyTransitionResult(
                executed=False,
                dry_run=dry_run,
                action=action,
                status=status,
                previous_state=pool.lifecycle_state,
                new_state=pool.lifecycle_state,
                namespace=pool.namespace,
                standby_deployment=pool.standby_deployment,
                opa_allowed=True,
                spec_replicas=pool.spec_replicas,
                ready_replicas=pool.ready_replicas,
                active_traffic_pods=active_now,
                verified_ready=(pool.ready_replicas >= pool.spec_replicas if pool.deployment_deployed else False),
                traffic_isolated=(active_now == 0),
                command_preview="none (standby capacity unchanged)",
                reason=(
                    f"Decision '{decision}' maintains standby pool state '{pool.lifecycle_state}' "
                    f"(active_traffic_pods={active_now}, traffic_isolated={active_now == 0})."
                ),
                timestamp_iso=ts_iso,
            )

        if decision == "SCALE_UP" and recommended_replicas > current_replicas:
            extra_needed = min(self.cfg.max_standby_replicas, max(1, recommended_replicas - current_replicas))
            return self.activate(
                desired_active_pods=extra_needed,
                opa_allowed=opa_allowed,
                opa_policy_status=opa_policy_status,
                dry_run=dry_run,
            )

        if decision == "SCALE_DOWN" and recommended_replicas < current_replicas:
            return self.deactivate(
                opa_allowed=opa_allowed,
                opa_policy_status=opa_policy_status,
                dry_run=dry_run,
                scale_to_warm=False,
            )

        pool = self.get_standby_status()
        action = "DRY_RUN_STANDBY_HOLD" if dry_run else "STANDBY_HOLD"
        status = f"STANDBY_HOLD_{pool.lifecycle_state}"
        log.info(
            "ts=%s | decision=%s | standby_state=%s | ready=%d | active_traffic_pods=%d | dry_run=%s",
            ts_iso,
            decision,
            pool.lifecycle_state,
            pool.ready_replicas,
            len(pool.active_traffic_pods),
            dry_run,
        )
        return StandbyTransitionResult(
            executed=False,
            dry_run=dry_run,
            action=action,
            status=status,
            previous_state=pool.lifecycle_state,
            new_state=pool.lifecycle_state,
            namespace=pool.namespace,
            standby_deployment=pool.standby_deployment,
            opa_allowed=True,
            spec_replicas=pool.spec_replicas,
            ready_replicas=pool.ready_replicas,
            active_traffic_pods=len(pool.active_traffic_pods),
            verified_ready=(pool.ready_replicas >= pool.spec_replicas if pool.deployment_deployed else False),
            traffic_isolated=(len(pool.active_traffic_pods) == 0),
            command_preview="none (HOLD maintains traffic-isolated standby state)",
            reason=(
                f"Decision '{decision}' maintains standby pool state '{pool.lifecycle_state}' "
                f"(active_traffic_pods={len(pool.active_traffic_pods)}, traffic_isolated={len(pool.active_traffic_pods) == 0})."
            ),
            timestamp_iso=ts_iso,
        )
