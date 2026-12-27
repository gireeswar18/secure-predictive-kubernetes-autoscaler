"""Scaling calculation engine with target utilization, hysteresis, cooldown, and resource guardrails."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional

from src.autoscaler.config import ScalingPolicyConfig


@dataclass(frozen=True)
class ScalingRecommendation:
    """Structured scaling recommendation produced before OPA policy validation."""

    decision: str
    current_replicas: int
    raw_desired_replicas: int
    recommended_replicas: int
    predicted_cpu_util_percent: float
    target_cpu_util_percent: float
    projected_cpu_per_replica_percent: float
    guardrails_triggered: List[str]
    reason: str


class ScalingPolicyEngine:
    """Calculates replica recommendations from predicted CPU utilization and safety bounds."""

    def __init__(self, cfg: ScalingPolicyConfig) -> None:
        self.cfg = cfg

    def _max_replicas_by_cluster_resources(self) -> tuple[int, int]:
        cpu_budget = self.cfg.node_allocatable_cpu_cores * self.cfg.max_cluster_cpu_utilization_fraction
        mem_budget = self.cfg.node_allocatable_mem_mib * self.cfg.max_cluster_mem_utilization_fraction
        max_by_cpu = max(1, int(math.floor(cpu_budget / self.cfg.per_replica_cpu_request_cores)))
        max_by_mem = max(1, int(math.floor(mem_budget / self.cfg.per_replica_mem_request_mib)))
        return max_by_cpu, max_by_mem

    def recommend(
        self,
        predicted_cpu_util_percent: float,
        current_replicas: int,
        now_epoch: float,
        last_scale_epoch: Optional[float] = None,
    ) -> ScalingRecommendation:
        """Compute desired replica count and decision with hysteresis, cooldown, and resource guardrails."""
        if current_replicas < 1:
            raise ValueError(f"current_replicas must be >= 1, got {current_replicas}")
        if not math.isfinite(predicted_cpu_util_percent) or predicted_cpu_util_percent < 0.0:
            raise ValueError(f"Invalid predicted_cpu_util_percent: {predicted_cpu_util_percent}")

        guardrails: List[str] = []
        target = self.cfg.target_cpu_util_percent
        total_cpu_pct = current_replicas * predicted_cpu_util_percent
        raw_desired = max(1, int(math.ceil(total_cpu_pct / target)))

        # Step 1: Apply hysteresis band around target CPU utilization
        if predicted_cpu_util_percent >= self.cfg.scale_up_threshold_percent:
            if raw_desired <= current_replicas:
                # Exact threshold equality (e.g. 50.0% with target 50.0%) still scales up by 1 before bounds/guardrails.
                raw_desired = current_replicas + 1
            desired = max(current_replicas, raw_desired)
            intent = "SCALE_UP" if desired > current_replicas else "HOLD"
            reason = (
                f"Predicted CPU {predicted_cpu_util_percent:.2f}% >= scale_up_threshold "
                f"{self.cfg.scale_up_threshold_percent:.2f}% (target {target:.2f}%)."
            )
        elif predicted_cpu_util_percent <= self.cfg.scale_down_threshold_percent:
            desired = min(current_replicas, raw_desired)
            # Oscillation guard: avoid scaling down if remaining replicas would exceed scale-up threshold
            if desired < current_replicas:
                projected_after_down = total_cpu_pct / desired
                if projected_after_down >= self.cfg.scale_up_threshold_percent:
                    desired = current_replicas
                    guardrails.append("scale_down_oscillation_guard")
                    intent = "HOLD"
                    reason = (
                        f"Predicted CPU {predicted_cpu_util_percent:.2f}% <= scale_down_threshold, "
                        f"but scaling down would project {projected_after_down:.2f}%/replica >= "
                        f"scale_up_threshold ({self.cfg.scale_up_threshold_percent:.2f}%)."
                    )
                else:
                    intent = "SCALE_DOWN"
                    reason = (
                        f"Predicted CPU {predicted_cpu_util_percent:.2f}% <= scale_down_threshold "
                        f"{self.cfg.scale_down_threshold_percent:.2f}% (target {target:.2f}%)."
                    )
            else:
                intent = "HOLD"
                reason = (
                    f"Predicted CPU {predicted_cpu_util_percent:.2f}% <= scale_down_threshold, "
                    f"already at proportional/minimum replicas ({current_replicas})."
                )
        else:
            desired = current_replicas
            intent = "HOLD"
            reason = (
                f"Predicted CPU {predicted_cpu_util_percent:.2f}% within hysteresis deadband "
                f"({self.cfg.scale_down_threshold_percent:.2f}%..{self.cfg.scale_up_threshold_percent:.2f}%)."
            )

        # Step 2: Enforce configured min/max replica bounds
        if desired < self.cfg.min_replicas:
            desired = self.cfg.min_replicas
            guardrails.append("min_replicas_floor")
        if desired > self.cfg.max_replicas:
            desired = self.cfg.max_replicas
            guardrails.append("max_replicas_cap")

        # Step 3: Enforce node/cluster resource guardrails
        max_by_cpu, max_by_mem = self._max_replicas_by_cluster_resources()
        resource_cap = min(max_by_cpu, max_by_mem)
        if desired > resource_cap:
            desired = max(self.cfg.min_replicas, resource_cap)
            guardrails.append(f"cluster_resource_cap(max={resource_cap})")

        # Step 4: Enforce cooldown on any replica change
        if desired != current_replicas and last_scale_epoch is not None:
            elapsed = now_epoch - last_scale_epoch
            if elapsed < self.cfg.cooldown_seconds:
                remaining = int(math.ceil(self.cfg.cooldown_seconds - elapsed))
                guardrails.append(f"cooldown_active({remaining}s_remaining)")
                desired = current_replicas
                intent = "HOLD_COOLDOWN"
                reason = (
                    f"Cooldown active ({remaining}s remaining of {self.cfg.cooldown_seconds}s); "
                    f"holding at {current_replicas} replicas."
                )

        if desired == current_replicas and intent in ("SCALE_UP", "SCALE_DOWN"):
            intent = "HOLD_GUARDRAIL" if guardrails else "HOLD"
        elif desired > current_replicas:
            intent = "SCALE_UP"
        elif desired < current_replicas:
            intent = "SCALE_DOWN"

        projected_per_replica = total_cpu_pct / desired
        return ScalingRecommendation(
            decision=intent,
            current_replicas=current_replicas,
            raw_desired_replicas=raw_desired,
            recommended_replicas=desired,
            predicted_cpu_util_percent=round(predicted_cpu_util_percent, 4),
            target_cpu_util_percent=target,
            projected_cpu_per_replica_percent=round(projected_per_replica, 4),
            guardrails_triggered=guardrails,
            reason=reason,
        )
