import { escapeHtml, fmtUtc } from "../api.js";
import { statusBadge } from "../components.js";

export async function renderEvents(root, data, { state, setEventFilters, refreshNow }) {
  const events = data.events || [];
  const logs = data.logs || {};
  const filters = state.eventFilters;

  const eventRows = events.length
    ? events
        .map(
          (ev) => `
          <tr>
            <td class="mono small">${escapeHtml(fmtUtc(ev.timestamp_iso))}</td>
            <td><span class="tag">${escapeHtml(ev.component || ev.source || "-")}</span></td>
            <td>${statusBadge(ev.severity || "INFO")}</td>
            <td class="mono small">${escapeHtml(ev.event_type || "-")}</td>
            <td class="small">${escapeHtml(ev.description || "-")}</td>
            <td class="mono small">${escapeHtml(ev.outcome || "-")}</td>
          </tr>
        `
        )
        .join("")
    : `<tr><td colspan="6" class="muted">No events matched the selected filters.</td></tr>`;

  const logBoxes = Object.entries(logs)
    .map(
      ([target, info]) => `
      <div class="card">
        <div class="card-header">
          <span class="card-title">${escapeHtml(target)} (tail 15)</span>
          ${statusBadge(info.error ? "WARN" : "ACTIVE")}
        </div>
        <pre class="code-box mono">${escapeHtml(info.error ? info.error : (info.lines || []).join("\n") || "(no recent log output)")}</pre>
      </div>
    `
    )
    .join("");

  root.innerHTML = `
    <div class="card">
      <div class="card-header">
        <span class="card-title">Unified System Timeline (${data.total_count ?? events.length} events)</span>
        <div class="filter-bar">
          <select id="ev-comp-filter">
            <option value="">All Components</option>
            <option value="ddos-gateway" ${filters.component === "ddos-gateway" ? "selected" : ""}>ddos-gateway</option>
            <option value="prediction-service" ${filters.component === "prediction-service" ? "selected" : ""}>prediction-service</option>
            <option value="autoscaler" ${filters.component === "autoscaler" ? "selected" : ""}>autoscaler</option>
            <option value="opa" ${filters.component === "opa" ? "selected" : ""}>opa</option>
            <option value="kubernetes" ${filters.component === "kubernetes" ? "selected" : ""}>kubernetes</option>
          </select>
          <select id="ev-sev-filter">
            <option value="">All Severities</option>
            <option value="INFO" ${filters.severity === "INFO" ? "selected" : ""}>INFO</option>
            <option value="WARNING" ${filters.severity === "WARNING" ? "selected" : ""}>WARNING</option>
            <option value="ERROR" ${filters.severity === "ERROR" ? "selected" : ""}>ERROR</option>
          </select>
          <input id="ev-type-filter" type="text" placeholder="Filter event type..." value="${escapeHtml(filters.event_type)}" />
          <button id="ev-apply-btn" class="btn btn-secondary">Apply</button>
        </div>
      </div>
      <div class="table-wrap">
        <table>
          <thead><tr><th>Timestamp</th><th>Component</th><th>Severity</th><th>Event Type</th><th>Description</th><th>Outcome</th></tr></thead>
          <tbody>${eventRows}</tbody>
        </table>
      </div>
    </div>
    <div class="grid-2">${logBoxes}</div>
  `;

  const apply = async () => {
    setEventFilters({
      component: document.getElementById("ev-comp-filter").value,
      severity: document.getElementById("ev-sev-filter").value,
      event_type: document.getElementById("ev-type-filter").value.trim(),
    });
    await refreshNow();
  };
  document.getElementById("ev-apply-btn").onclick = apply;
}
