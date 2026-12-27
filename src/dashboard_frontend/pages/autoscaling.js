import { api, escapeHtml, fmtNum, fmtUtc } from "../api.js";
import {
  confirmDialog,
  kpiCard,
  normalizeOpaStatus,
  noticeBox,
  showToast,
  statusBadge,
  summarizeApplicationPods,
} from "../components.js";

function formatExecutionSummary(latest, act) {
  if (!latest?.available) {
    return {
      badge: "NOT EXECUTED",
      label: "NOT EXECUTED",
      detail: "No evaluation cycle executed yet.",
    };
  }
  const mutated = Boolean(act.actuation_executed || act.standby_executed);
  const action = String(act.execution_action || "NOOP").toUpperCase();
  if (mutated) {
    return {
      badge: "EXECUTED",
      label: "REPLICA CHANGE EXECUTED",
      detail: `${action} mutated Kubernetes workload replicas.`,
    };
  }
  if (action === "NOOP" || action === "NO_ACTUATION") {
    return {
      badge: "NOOP",
      label: "NOOP (No Replica Change)",
      detail: "No Kubernetes replica change was performed.",
    };
  }
  return {
    badge: "NOT EXECUTED",
    label: `${action} (Not Executed)`,
    detail: "Kubernetes workload was not modified.",
  };
}

function renderStandbyAndPodsBlock(podsData) {
  const s = summarizeApplicationPods(podsData);
  if (!s.available) {
    return `
      <div class="card">
        <div class="card-header">
          <span class="card-title">Active &amp; Standby Pod Counts (lstm-experiments)</span>
          ${statusBadge("UNAVAILABLE")}
        </div>
        ${noticeBox(`Unable to retrieve Kubernetes pod counts: ${s.error}`, "warn")}
      </div>
    `;
  }

  const podRows = s.pods.length
    ? s.pods
        .map(
          (p) => `
          <tr>
            <td class="mono small">${escapeHtml(p.name)}</td>
            <td>${statusBadge(p.role)}</td>
            <td>${statusBadge(p.ready ? "READY" : p.phase || "UNAVAILABLE")}</td>
            <td class="mono small">${escapeHtml(String(p.restarts ?? 0))}</td>
            <td class="small">${p.receives_primary_service_traffic ? "Primary traffic" : "Isolated standby"}</td>
          </tr>
        `
        )
        .join("")
    : `<tr><td colspan="5" class="muted">No application or standby pods found in lstm-experiments.</td></tr>`;

  return `
    <div class="card">
      <div class="card-header">
        <span class="card-title">Active &amp; Standby Pods (lstm-experiments)</span>
        <span class="small muted">Actual Kubernetes API state</span>
      </div>
      <div class="grid-4">
        ${kpiCard("Active Primary Pods", String(s.activePrimary), "Serving primary workload", statusBadge(s.activePrimary > 0 ? "ACTIVE" : "UNAVAILABLE"))}
        ${kpiCard("Promoted Standby Pods", String(s.promotedStandby), "Promoted to active traffic", statusBadge(s.promotedStandby > 0 ? "ACTIVE" : "INACTIVE"))}
        ${kpiCard("Inactive Warm Standby", String(s.inactiveWarmStandby), "Isolated until promoted", statusBadge(s.inactiveWarmStandby > 0 ? "WARM" : "INACTIVE"))}
        ${kpiCard("Total Standby Pods", String(s.totalStandby), "Promoted + inactive warm standby", statusBadge(s.totalStandby > 0 ? "WARM" : "INACTIVE"))}
      </div>
      <details class="details-panel" style="margin-top:12px;">
        <summary class="small muted">Show Pod Details (${s.pods.length} pods in lstm-experiments)</summary>
        <div class="table-wrap" style="margin-top:8px;">
          <table>
            <thead><tr><th>Pod Name</th><th>Role</th><th>Readiness</th><th>Restarts</th><th>Traffic</th></tr></thead>
            <tbody>${podRows}</tbody>
          </table>
        </div>
      </details>
    </div>
  `;
}

export async function renderAutoscaling(root, data, { refreshNow }) {
  const health = data.health || {};
  const status = data.status || {};
  const latest = data.latest || {};
  const thresholds = data.thresholds || {};
  const history = data.history || [];
  const podsData = data.podsData || {};

  const rec = latest.recommendation || {};
  const opa = latest.opa_result || status.last_opa_result || {};
  const act = latest.autoscaler_result || {};
  const k8sBefore = latest.kubernetes_before || {};

  const dryRun = status.dry_run !== undefined ? status.dry_run : latest.dry_run;
  const modeLabel = status.mode || (dryRun === false ? "LIVE" : dryRun === true ? "DRY_RUN" : "Unavailable");
  const curReplicas = status.current_replicas ?? data.k8s_current_replicas ?? rec.current_replicas ?? k8sBefore.active_pod_count;
  const desReplicas = status.desired_replicas ?? rec.recommended_replicas;
  const hasCurReplicas = curReplicas !== undefined && curReplicas !== null;
  const hasDesReplicas = desReplicas !== undefined && desReplicas !== null;
  const replicaDisplay = hasCurReplicas
    ? `${curReplicas} -> ${hasDesReplicas ? desReplicas : "NOT EVALUATED"}`
    : "Unavailable";
  const rawDecision = rec.decision || latest.proposed_action || status.last_scaling_decision;
  const proposedDecision = rawDecision && String(rawDecision).toUpperCase() !== "NONE" ? rawDecision : "NOT EVALUATED";

  const predCpu = (latest.prediction || {}).predicted_cpu_util_percent ?? rec.predicted_cpu_util_percent;
  const hasPred = predCpu !== null && predCpu !== undefined;
  const opaInfo = normalizeOpaStatus(opa, latest.reason);
  const execInfo = formatExecutionSummary(latest, act);

  const histRows = history.length
    ? history
        .slice(0, 25)
        .map((h) => {
          const r = h.recommendation || {};
          const o = normalizeOpaStatus(h.opa_result, h.reason);
          const a = h.autoscaler_result || {};
          const mutated = Boolean(a.actuation_executed || a.standby_executed);
          const execAction = String(a.execution_action || h.cycle_status || "NOOP").toUpperCase();
          const execLabel = mutated ? `${execAction} (Changed)` : execAction === "NOOP" || execAction === "NO_ACTUATION" ? "NOOP (No Change)" : execAction;
          const decisionText = r.decision || h.proposed_action || "NOT EVALUATED";
          const repText =
            r.current_replicas !== undefined && r.recommended_replicas !== undefined
              ? `${r.current_replicas} -> ${r.recommended_replicas}`
              : "Unavailable";
          return `
            <tr>
              <td class="mono small">${escapeHtml(fmtUtc(h.evaluated_at_iso))}</td>
              <td>${statusBadge(h.mode || (h.dry_run ? "DRY_RUN" : "LIVE"))}</td>
              <td class="mono">${fmtNum((h.prediction || {}).predicted_cpu_util_percent ?? r.predicted_cpu_util_percent, 2, "%")}</td>
              <td>${statusBadge(decisionText)}</td>
              <td class="mono small">${escapeHtml(repText)}</td>
              <td>${statusBadge(o.state)}</td>
              <td>${statusBadge(mutated ? "EXECUTED" : "NOOP")} <span class="mono small">${escapeHtml(execLabel)}</span></td>
              <td class="small muted">${escapeHtml(o.state === "DENY" ? o.explanation : h.reason || "-")}</td>
            </tr>
          `;
        })
        .join("")
    : `<tr><td colspan="8" class="muted">No autoscaler evaluation cycles recorded yet.</td></tr>`;

  root.innerHTML = `
    <div class="grid-4">
      ${kpiCard(
        "Current / Desired Replicas",
        replicaDisplay,
        `Guardrail: ${thresholds.min_replicas ?? 1}–${thresholds.max_replicas ?? 5} replicas`,
        statusBadge(proposedDecision)
      )}
      ${kpiCard(
        "Operating Mode",
        modeLabel,
        `AUTO_CYCLE=${status.auto_cycle_enabled ?? false}`,
        statusBadge(modeLabel)
      )}
      ${kpiCard(
        "Latest Prediction",
        hasPred ? fmtNum(predCpu, 2, "%") : "Unavailable",
        hasPred ? `Target CPU: ${fmtNum(thresholds.target_cpu_util_percent, 0, "%")}` : "No eligible prediction evaluated",
        statusBadge(hasPred ? "READY" : "UNAVAILABLE")
      )}
      ${kpiCard(
        "OPA Validation",
        opaInfo.state,
        opaInfo.explanation,
        statusBadge(opaInfo.state)
      )}
    </div>

    <div class="card">
      <div class="card-header">
        <span class="card-title">Proposed Decision vs OPA Validation vs Kubernetes Execution</span>
        <div class="action-row">
          <button id="eval-cycle-btn" class="btn btn-primary" ${health._ok ? "" : "disabled"}>
            Evaluate Scaling (${dryRun === false ? "LIVE" : "DRY_RUN"})
          </button>
        </div>
      </div>
      ${noticeBox(
        `DRY_RUN=${String(dryRun)} | AUTO_CYCLE_ENABLED=${String(status.auto_cycle_enabled ?? false)}. OPA ALLOW confirms policy compliance only; Kubernetes replicas only change when Execution reports REPLICA CHANGE EXECUTED.`,
        dryRun === false ? "warn" : "info"
      )}
      <div class="pipeline-row" style="margin-top:12px;">
        <div class="pipeline-step">
          <div class="small muted">1. Proposed Scaling Decision</div>
          <div style="margin:4px 0;">${statusBadge(proposedDecision)}</div>
          <div class="mono small">${escapeHtml(
            hasCurReplicas
              ? `${curReplicas} -> ${hasDesReplicas ? desReplicas : "NOT EVALUATED"} replicas`
              : "Unavailable"
          )}</div>
        </div>
        <span class="pipeline-arrow">-></span>
        <div class="pipeline-step">
          <div class="small muted">2. OPA Policy Validation</div>
          <div style="margin:4px 0;">${statusBadge(opaInfo.state)}</div>
          <div class="small muted">${escapeHtml(opaInfo.explanation)}</div>
        </div>
        <span class="pipeline-arrow">-></span>
        <div class="pipeline-step">
          <div class="small muted">3. Actual Kubernetes Execution</div>
          <div style="margin:4px 0;">${statusBadge(execInfo.badge)}</div>
          <div class="small muted">${escapeHtml(`${execInfo.label}: ${execInfo.detail}`)}</div>
        </div>
      </div>
    </div>

    ${renderStandbyAndPodsBlock(podsData)}

    <div class="card">
      <div class="card-header">
        <span class="card-title">Recent Scaling History (${history.length})</span>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Evaluated At</th>
              <th>Mode</th>
              <th>Pred CPU</th>
              <th>Proposed</th>
              <th>Replicas</th>
              <th>OPA Result</th>
              <th>K8s Execution</th>
              <th>Reason</th>
            </tr>
          </thead>
          <tbody>${histRows}</tbody>
        </table>
      </div>
    </div>
  `;

  const evalBtn = document.getElementById("eval-cycle-btn");
  if (evalBtn) {
    evalBtn.onclick = async () => {
      const res = await confirmDialog({
        title: "Evaluate Scaling Policy?",
        body: `Current autoscaler mode is ${modeLabel}. Only execute LIVE cycles when intentionally validating live scaling.`,
        danger: dryRun === false,
      });
      if (!res.confirmed) return;
      try {
        const out = await api.triggerAutoscalerCycle();
        showToast(`Cycle result: ${out.cycle_status || out.proposed_action || "done"}`);
        await refreshNow();
      } catch (err) {
        showToast(err.message, true);
      }
    };
  }
}
