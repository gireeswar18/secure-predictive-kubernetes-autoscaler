import { escapeHtml, fmtNum } from "../api.js";
import { kpiCard, noticeBox, statusBadge } from "../components.js";

function renderPodTable(pods, emptyText) {
  if (!pods.length) {
    return `<p class="muted small">${escapeHtml(emptyText)}</p>`;
  }
  const rows = pods
    .map((p) => {
      const u = p.usage || {};
      const cpu = u.cpu_millicores !== undefined && u.cpu_millicores !== null ? `${u.cpu_millicores}m` : "Unavailable";
      const mem = u.memory_mib !== undefined && u.memory_mib !== null ? `${u.memory_mib}Mi` : "Unavailable";
      const labels = Object.entries(p.labels || {})
        .slice(0, 6)
        .map(([k, v]) => `<span class="tag">${escapeHtml(k)}=${escapeHtml(v)}</span>`)
        .join("");
      return `
        <tr>
          <td class="mono small">${escapeHtml(p.name)}</td>
          <td>${statusBadge(p.role)}</td>
          <td>${statusBadge(p.ready ? "READY" : p.phase)}</td>
          <td class="mono">${escapeHtml(String(p.restarts ?? 0))}</td>
          <td class="mono small">${escapeHtml(`${cpu} / ${mem}`)}</td>
          <td class="mono small">${escapeHtml(p.pod_ip || "-")}</td>
          <td>${p.receives_primary_service_traffic ? statusBadge("ACTIVE") : `<span class="muted small">Isolated</span>`}</td>
          <td><div class="tag-list">${labels}</div></td>
        </tr>
      `;
    })
    .join("");
  return `
    <div class="table-wrap">
      <table>
        <thead>
          <tr><th>Pod</th><th>Role</th><th>Ready</th><th>Restarts</th><th>Usage (CPU/Mem)</th><th>Pod IP</th><th>Service/workload-primary</th><th>Labels</th></tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
  `;
}

export async function renderPods(root, data) {
  const exp = data.lstm_experiments || {};
  const sys = data.project_system || {};
  const cap = data.standby_capabilities || {};

  const expPods = exp.pods || [];
  const activePrimary = expPods.filter((p) => p.role === "primary_active");
  const promotedStandby = expPods.filter((p) => p.role === "standby_promoted");
  const warmStandby = expPods.filter((p) => p.role === "standby_warm_inactive");
  const otherWorkloads = expPods.filter((p) => p.role === "workload_other");

  const primarySvc = (exp.services || []).find((s) => s.name === "workload-primary");
  const primaryEps = primarySvc ? primarySvc.endpoints || [] : [];

  const depRows = (exp.deployments || [])
    .map(
      (d) => `
      <tr>
        <td class="mono">${escapeHtml(d.name)}</td>
        <td class="mono">${escapeHtml(`${d.ready_replicas}/${d.spec_replicas}`)}</td>
        <td class="mono small">${escapeHtml(d.requests?.cpu || "-")} / ${escapeHtml(d.limits?.cpu || "-")}</td>
        <td class="mono small">${escapeHtml(d.requests?.memory || "-")} / ${escapeHtml(d.limits?.memory || "-")}</td>
        <td class="mono small">${escapeHtml(d.image || "-")}</td>
      </tr>
    `
    )
    .join("");

  root.innerHTML = `
    <div class="grid-4">
      ${kpiCard("Active Primary Pods", String(activePrimary.length), "Serving Service/workload-primary", statusBadge(activePrimary.length > 0 ? "ACTIVE" : "UNAVAILABLE"))}
      ${kpiCard("Promoted Standby Pods", String(promotedStandby.length), "Standby labeled app=workload-primary", statusBadge(promotedStandby.length > 0 ? "ACTIVE" : "INACTIVE"))}
      ${kpiCard("Inactive Warm Standby", String(warmStandby.length), "Isolated from primary endpoints until promoted", statusBadge(warmStandby.length > 0 ? "WARM" : "INACTIVE"))}
      ${kpiCard("Primary Service Endpoints", String(primaryEps.length), primaryEps.map((e) => e.pod_name).join(", ") || "None", statusBadge(primaryEps.length > 0 ? "HEALTHY" : "UNAVAILABLE"))}
    </div>

    <div class="card">
      <div class="card-header">
        <span class="card-title">Standby Pool Governance & Limitations</span>
        <div class="action-row">
          <button class="btn" disabled title="No standalone standby promote API exists.">Promote Standby (Unavailable)</button>
          <button class="btn" disabled title="No standalone standby deactivate API exists.">Deactivate Standby (Unavailable)</button>
        </div>
      </div>
      ${noticeBox(cap.reason || "No standalone standby promote/deactivate endpoint exists on predictive-autoscaler; transitions occur exclusively inside OPA-approved autoscaler cycles.", "info")}
    </div>

    <div class="card">
      <div class="card-header"><span class="card-title">Application Deployments (lstm-experiments)</span></div>
      <div class="table-wrap">
        <table>
          <thead><tr><th>Deployment</th><th>Ready / Spec</th><th>CPU Req / Limit</th><th>Mem Req / Limit</th><th>Image</th></tr></thead>
          <tbody>${depRows || `<tr><td colspan="5" class="muted">Unavailable</td></tr>`}</tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <div class="card-header"><span class="card-title">Active Primary Workload Pods (${activePrimary.length})</span></div>
      ${renderPodTable(activePrimary, "No active primary pods found.")}
    </div>

    <div class="card">
      <div class="card-header"><span class="card-title">Promoted Standby Pods (${promotedStandby.length})</span></div>
      ${renderPodTable(promotedStandby, "No standby pods currently promoted.")}
    </div>

    <div class="card">
      <div class="card-header"><span class="card-title">Inactive Warm Standby Pods (${warmStandby.length})</span></div>
      ${renderPodTable(warmStandby, "No inactive warm standby pods found.")}
    </div>

    <div class="card">
      <div class="card-header"><span class="card-title">Secondary & Peer Workloads (${otherWorkloads.length})</span></div>
      ${renderPodTable(otherWorkloads, "No secondary workloads found.")}
    </div>

    <div class="card">
      <div class="card-header"><span class="card-title">Control-Plane Pods (project-system: ${(sys.pods || []).length})</span></div>
      ${renderPodTable(sys.pods || [], "Unable to load project-system pods.")}
    </div>
  `;
}
