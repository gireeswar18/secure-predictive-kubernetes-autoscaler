import { escapeHtml, fmtNum, fmtUtc } from "../api.js";
import { kpiCard, noticeBox, statusBadge } from "../components.js";

export async function renderOpa(root, data) {
  const health = data.opa_health || {};
  const policies = data.policies || [];
  const latest = data.latest_evaluation || null;
  const evals = data.evaluation_history || [];
  const k8sSec = data.kubernetes_security || {};
  const vaps = k8sSec.validating_admission_policies || [];

  const evalRows = evals.length
    ? evals
        .map(
          (ev) => `
          <tr>
            <td class="mono small">${escapeHtml(fmtUtc(ev.evaluated_at_iso))}</td>
            <td>${statusBadge(ev.opa_status || ev.opa_decision)}</td>
            <td class="mono small">${escapeHtml(`${ev.input_decision || "?"} (${ev.current_replicas ?? "?"}->${ev.recommended_replicas ?? "?"})`)}</td>
            <td class="mono">${fmtNum(ev.predicted_cpu_util_percent, 2, "%")}</td>
            <td>${statusBadge(ev.actuation_executed ? "SUCCEEDED" : ev.mode || "DRY_RUN")}</td>
            <td class="small muted">${escapeHtml((ev.violations || []).length ? ev.violations.join("; ") : ev.reason || "-")}</td>
          </tr>
        `
        )
        .join("")
    : `<tr><td colspan="6" class="muted">No OPA evaluation records recorded yet by predictive-autoscaler.</td></tr>`;

  const regoBlocks = policies.length
    ? policies
        .map(
          (p) => `
          <div class="card">
            <div class="card-header">
              <span class="card-title">Loaded Rego Policy: ${escapeHtml(p.id || "unknown")}</span>
              ${statusBadge("HEALTHY")}
            </div>
            <pre class="code-box mono">${escapeHtml(p.raw || "(empty)")}</pre>
          </div>
        `
        )
        .join("")
    : noticeBox(`No OPA policies returned (${data.policies_error || "unavailable"}).`, "warn");

  const vapRows = vaps.length
    ? vaps
        .map(
          (v) => `
          <tr>
            <td class="mono small">${escapeHtml(v.name)}</td>
            <td class="mono small">${escapeHtml((v.failure_policy || "-"))}</td>
            <td class="mono small">${escapeHtml(JSON.stringify(v.validations || []))}</td>
          </tr>
        `
        )
        .join("")
    : `<tr><td colspan="3" class="muted">No ValidatingAdmissionPolicies returned.</td></tr>`;

  root.innerHTML = `
    <div class="grid-4">
      ${kpiCard("OPA Engine Health", health._ok ? "Healthy" : "Unavailable", `Policies loaded: ${policies.length}`, statusBadge(health._ok ? "HEALTHY" : "UNAVAILABLE"))}
      ${kpiCard("Latest OPA Decision", latest ? latest.opa_status || latest.opa_decision : "Unavailable", latest ? `Evaluated: ${fmtUtc(latest.evaluated_at_iso)}` : "No evaluations yet", statusBadge(latest ? latest.opa_status : "UNAVAILABLE"))}
      ${kpiCard("Policy Compliance", latest ? (latest.allowed ? "Allowed" : "Denied") : "Unavailable", latest ? `Proposed: ${latest.input_decision} (${latest.current_replicas}->${latest.recommended_replicas})` : "-", statusBadge(latest?.allowed ? "ALLOW" : "DENY"))}
      ${kpiCard("Cluster Guardrails", `${vaps.length} Admission Policies`, "Minimum scoped RBAC + ValidatingAdmissionPolicy", statusBadge(vaps.length > 0 ? "ACTIVE" : "INFO"))}
    </div>

    ${noticeBox("OPA evaluation (ALLOW/DENY) governs whether the autoscaler may proceed. In DRY_RUN mode, OPA_ALLOW confirms policy compliance while Kubernetes mutation stays disabled.", "info")}

    <div class="card">
      <div class="card-header"><span class="card-title">OPA Evaluation History (${evals.length})</span></div>
      <div class="table-wrap">
        <table>
          <thead><tr><th>Evaluated At</th><th>OPA Decision</th><th>Proposed Change</th><th>Pred CPU</th><th>Execution State</th><th>Reason / Violations</th></tr></thead>
          <tbody>${evalRows}</tbody>
        </table>
      </div>
    </div>

    ${regoBlocks}

    <div class="card">
      <div class="card-header"><span class="card-title">Kubernetes ValidatingAdmissionPolicies</span></div>
      <div class="table-wrap">
        <table>
          <thead><tr><th>Policy Name</th><th>Failure Policy</th><th>CEL Validation Rules</th></tr></thead>
          <tbody>${vapRows}</tbody>
        </table>
      </div>
    </div>
  `;
}
