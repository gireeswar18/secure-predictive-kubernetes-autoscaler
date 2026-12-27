"""Kubernetes AppsV1 Deployment actuator with strict dry-run safeguard and verification."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import subprocess
import time
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence

from src.autoscaler.config import KubernetesConfig


log = logging.getLogger("predictive-autoscaler-k8s-actuator")


class KubernetesAPIError(RuntimeError):
    """Raised when reading or updating a Kubernetes Deployment fails."""


@dataclass(frozen=True)
class DeploymentStatus:
    """Snapshot of a Kubernetes AppsV1 Deployment replica and readiness state."""

    namespace: str
    deployment_name: str
    spec_replicas: int
    status_replicas: int
    ready_replicas: int
    available_replicas: int
    updated_replicas: int
    generation: Optional[int] = None
    observed_generation: Optional[int] = None


@dataclass(frozen=True)
class ActuationResult:
    """Structured result and audit details from Kubernetes Deployment actuation."""

    executed: bool
    dry_run: bool
    action: str
    status: str
    namespace: str
    deployment_name: str
    previous_replicas: Optional[int]
    requested_replicas: Optional[int]
    resulting_replicas: Optional[int]
    ready_replicas: Optional[int]
    available_replicas: Optional[int]
    verified: bool
    command_preview: str
    reason: str
    timestamp_iso: str


class KubernetesActuator(Protocol):
    """Protocol for Kubernetes Deployment state inspection and replica actuation."""

    def get_deployment_status(self, namespace: str, deployment_name: str) -> DeploymentStatus:
        ...

    def apply_replica_change(
        self,
        namespace: str,
        deployment_name: str,
        target_replicas: int,
        dry_run: bool = True,
        current_state: Optional[DeploymentStatus] = None,
    ) -> ActuationResult:
        ...


CommandRunner = Callable[[Sequence[str], float], subprocess.CompletedProcess[str]]


def _default_command_runner(cmd: Sequence[str], timeout_sec: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(cmd),
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class KubectlAppsV1Actuator:
    """Applies approved replica counts via Kubernetes AppsV1 Deployment scale API (`kubectl`)."""

    def __init__(
        self,
        cfg: Optional[KubernetesConfig] = None,
        runner_fn: Optional[CommandRunner] = None,
        sleep_fn: Optional[Callable[[float], None]] = None,
    ) -> None:
        self.cfg = cfg or KubernetesConfig()
        self._runner = runner_fn or _default_command_runner
        self._sleep = sleep_fn or time.sleep

    def _run_kubectl(self, args: Sequence[str]) -> str:
        cmd = [self.cfg.kubectl_bin, *args]
        try:
            proc = self._runner(cmd, self.cfg.request_timeout_sec)
        except subprocess.TimeoutExpired as exc:
            raise KubernetesAPIError(
                f"Kubernetes API command timed out after {self.cfg.request_timeout_sec}s: {' '.join(cmd)}"
            ) from exc
        except OSError as exc:
            raise KubernetesAPIError(f"Failed to invoke Kubernetes CLI '{self.cfg.kubectl_bin}': {exc}") from exc

        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            raise KubernetesAPIError(f"Kubernetes API error (exit {proc.returncode}): {err}")
        return proc.stdout

    @staticmethod
    def _parse_deployment_status(
        payload: Dict[str, Any],
        namespace: str,
        deployment_name: str,
    ) -> DeploymentStatus:
        spec = payload.get("spec")
        if not isinstance(spec, dict) or spec.get("replicas") is None:
            raise KubernetesAPIError(
                f"Malformed Deployment payload for {namespace}/{deployment_name}: missing spec.replicas"
            )
        status = payload.get("status") if isinstance(payload.get("status"), dict) else {}
        metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}

        return DeploymentStatus(
            namespace=namespace,
            deployment_name=deployment_name,
            spec_replicas=int(spec["replicas"]),
            status_replicas=int(status.get("replicas") or 0),
            ready_replicas=int(status.get("readyReplicas") or 0),
            available_replicas=int(status.get("availableReplicas") or 0),
            updated_replicas=int(status.get("updatedReplicas") or 0),
            generation=int(metadata["generation"]) if metadata.get("generation") is not None else None,
            observed_generation=(
                int(status["observedGeneration"]) if status.get("observedGeneration") is not None else None
            ),
        )

    def get_deployment_status(self, namespace: str, deployment_name: str) -> DeploymentStatus:
        """Read current Deployment spec and readiness status from the cluster (read-only)."""
        if not namespace or not deployment_name:
            raise KubernetesAPIError("namespace and deployment_name must be non-empty.")
        raw = self._run_kubectl(
            ["get", "deployment", deployment_name, "-n", namespace, "-o", "json"]
        )
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise KubernetesAPIError(
                f"Invalid JSON returned for Deployment {namespace}/{deployment_name}: {exc}"
            ) from exc
        if not isinstance(parsed, dict):
            raise KubernetesAPIError(
                f"Expected JSON object for Deployment {namespace}/{deployment_name}."
            )
        return self._parse_deployment_status(parsed, namespace, deployment_name)

    def get_service_endpoints(self, namespace: str, service_name: str) -> List[Dict[str, Any]]:
        """Read Service EndpointSlice addresses and pod references (read-only)."""
        raw = self._run_kubectl(
            [
                "get",
                "endpointslice",
                "-n",
                namespace,
                "-l",
                f"kubernetes.io/service-name={service_name}",
                "-o",
                "json",
            ]
        )
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise KubernetesAPIError(
                f"Invalid EndpointSlice JSON for Service {namespace}/{service_name}: {exc}"
            ) from exc

        endpoints_out: List[Dict[str, Any]] = []
        for slice_obj in parsed.get("items") or []:
            if not isinstance(slice_obj, dict):
                continue
            for ep in slice_obj.get("endpoints") or []:
                if not isinstance(ep, dict):
                    continue
                target_ref = ep.get("targetRef") or {}
                conds = ep.get("conditions") or {}
                for addr in ep.get("addresses") or []:
                    endpoints_out.append(
                        {
                            "ip": str(addr),
                            "pod_name": str(target_ref.get("name") or ""),
                            "ready": bool(conds.get("ready", False)),
                            "serving": bool(conds.get("serving", conds.get("ready", False))),
                        }
                    )
        return endpoints_out

    def _build_scale_patch_args(self, namespace: str, deployment_name: str, target_replicas: int) -> List[str]:
        patch_body = json.dumps({"spec": {"replicas": int(target_replicas)}})
        return [
            "patch",
            "deployment",
            deployment_name,
            "-n",
            namespace,
            "--subresource=scale",
            "--type=merge",
            "-p",
            patch_body,
        ]

    def _verify_deployment_replicas(
        self,
        namespace: str,
        deployment_name: str,
        target_replicas: int,
    ) -> tuple[DeploymentStatus, bool]:
        """Re-read Deployment until spec and ready replicas match target_replicas or attempts exhaust."""
        latest = self.get_deployment_status(namespace, deployment_name)
        attempts = max(1, int(self.cfg.verify_attempts))
        for attempt in range(attempts):
            if (
                latest.spec_replicas == target_replicas
                and latest.ready_replicas >= target_replicas
                and latest.available_replicas >= target_replicas
            ):
                return latest, True
            if attempt < attempts - 1:
                self._sleep(self.cfg.verify_poll_interval_sec)
                latest = self.get_deployment_status(namespace, deployment_name)
        is_ready = (
            latest.spec_replicas == target_replicas
            and latest.ready_replicas >= target_replicas
            and latest.available_replicas >= target_replicas
        )
        return latest, is_ready

    def apply_replica_change(
        self,
        namespace: str,
        deployment_name: str,
        target_replicas: int,
        dry_run: bool = True,
        current_state: Optional[DeploymentStatus] = None,
    ) -> ActuationResult:
        """Apply or dry-run a replica count change for a Kubernetes AppsV1 Deployment."""
        ts_iso = _utc_now_iso()
        if not isinstance(target_replicas, int) or isinstance(target_replicas, bool) or target_replicas < 1:
            raise ValueError(f"target_replicas must be a positive integer, got {target_replicas!r}")

        current_state = current_state or self.get_deployment_status(namespace, deployment_name)
        prev = current_state.spec_replicas
        patch_args = self._build_scale_patch_args(namespace, deployment_name, target_replicas)
        cmd_preview = f"{self.cfg.kubectl_bin} {' '.join(patch_args)}"

        if target_replicas == prev:
            action = "DRY_RUN_NOOP" if dry_run else "NOOP"
            status = "DRY_RUN_NOOP" if dry_run else "NOOP"
            log.info(
                "ts=%s | target=%s/%s | action=%s | replicas=%d | dry_run=%s",
                ts_iso,
                namespace,
                deployment_name,
                action,
                prev,
                dry_run,
            )
            return ActuationResult(
                executed=False,
                dry_run=dry_run,
                action=action,
                status=status,
                namespace=namespace,
                deployment_name=deployment_name,
                previous_replicas=prev,
                requested_replicas=target_replicas,
                resulting_replicas=prev,
                ready_replicas=current_state.ready_replicas,
                available_replicas=current_state.available_replicas,
                verified=True,
                command_preview=cmd_preview,
                reason=f"Requested replicas ({target_replicas}) already matches Deployment replicas ({prev}); no change required.",
                timestamp_iso=ts_iso,
            )

        direction = "SCALE_UP" if target_replicas > prev else "SCALE_DOWN"

        if dry_run:
            action = f"DRY_RUN_{direction}"
            log.info(
                "ts=%s | target=%s/%s | action=%s | previous_replicas=%d | requested_replicas=%d | cmd=%s",
                ts_iso,
                namespace,
                deployment_name,
                action,
                prev,
                target_replicas,
                cmd_preview,
            )
            return ActuationResult(
                executed=False,
                dry_run=True,
                action=action,
                status="DRY_RUN_PLANNED",
                namespace=namespace,
                deployment_name=deployment_name,
                previous_replicas=prev,
                requested_replicas=target_replicas,
                resulting_replicas=prev,
                ready_replicas=current_state.ready_replicas,
                available_replicas=current_state.available_replicas,
                verified=True,
                command_preview=cmd_preview,
                reason=(
                    f"Dry-run guard active: would execute {direction} on {namespace}/{deployment_name} "
                    f"from {prev} to {target_replicas} replicas."
                ),
                timestamp_iso=ts_iso,
            )

        # Live actuation path (only executed when dry_run=False)
        self._run_kubectl(patch_args)
        verified_state, ready_ok = self._verify_deployment_replicas(
            namespace=namespace,
            deployment_name=deployment_name,
            target_replicas=target_replicas,
        )
        final_status = "APPLIED" if ready_ok else "VERIFICATION_PENDING"
        reason = (
            f"Applied {direction} on {namespace}/{deployment_name} from {prev} to {target_replicas} replicas "
            f"(spec={verified_state.spec_replicas}, ready={verified_state.ready_replicas}, "
            f"available={verified_state.available_replicas})."
        )
        log.info(
            "ts=%s | target=%s/%s | action=%s | previous=%d | resulting=%d | ready=%d | status=%s",
            ts_iso,
            namespace,
            deployment_name,
            direction,
            prev,
            verified_state.spec_replicas,
            verified_state.ready_replicas,
            final_status,
        )
        return ActuationResult(
            executed=True,
            dry_run=False,
            action=direction,
            status=final_status,
            namespace=namespace,
            deployment_name=deployment_name,
            previous_replicas=prev,
            requested_replicas=target_replicas,
            resulting_replicas=verified_state.spec_replicas,
            ready_replicas=verified_state.ready_replicas,
            available_replicas=verified_state.available_replicas,
            verified=ready_ok,
            command_preview=cmd_preview,
            reason=reason,
            timestamp_iso=ts_iso,
        )
