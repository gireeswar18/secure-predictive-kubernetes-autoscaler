import { api, escapeHtml, fmtUtc } from "../api.js";
import { confirmDialog, kpiCard, noticeBox, showToast, statusBadge } from "../components.js";

export async function renderControls(root, data, { state, setEventFilters, refreshNow }) {
  const auto = data.autoscaler || {};
  const pred = data.prediction || {};
  const tg = data.traffic_generator || {};
  const gw = data.ddos_gateway || {};
  const sup = data.supported_controls || {};
  const sched = pred.rolling_scheduler || {};
  const eventsData = data.eventsData || {};
  const events = eventsData.events || [];
  const logs = eventsData.logs || {};
  const filters = state.eventFilters || { component: "", severity: "", event_type: "" };

  const dryRun = auto.dry_run !== undefined ? auto.dry_run : true;
  const allowLive = Boolean(auto.allow_live_mode);

  const cycleDisabledReason = sup.trigger_autoscaler_cycle
    ? ""
    : "Disabled: predictive-autoscaler service is unavailable.";
  const predDisabledReason = sup.trigger_prediction_run
    ? ""
    : "Disabled: bilstm-prediction-service is unavailable.";
  const modeDisabledReason = allowLive
    ? ""
    : "Disabled: ALLOW_LIVE_MODE is false on the autoscaler deployment.";
  const trafficDisabledReason = sup.start_stop_traffic
    ? ""
    : "Disabled: traffic-generator service is unavailable.";
  const clearDisabledReason = sup.clear_ddos_blocks
    ? ""
    : "Disabled: ddos-gateway admin API is unavailable.";

  const eventRows = events.length
    ? events
        .slice(0, 30)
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
    ${noticeBox("Defaults remain DRY_RUN=true and AUTO_CYCLE_ENABLED=false. Live scaling requires explicit confirmation and your operator Bearer token.", "info")}

    <div class="grid-4">
      ${kpiCard("Autoscaler Mode", auto.mode || "Unavailable", `DRY_RUN=${auto.dry_run ?? true} | AUTO_CYCLE=${auto.auto_cycle_enabled ?? false}`, statusBadge(auto.mode || "UNAVAILABLE"))}
      ${kpiCard("Prediction Scheduler", sched.enabled ? "Running" : "Stopped", `Readiness: ${pred.readiness_state || "Unavailable"}`, statusBadge(sched.thread_alive ? "HEALTHY" : "UNAVAILABLE"))}
      ${kpiCard("Traffic Generator", tg.running ? `Active (${tg.mode})` : "Idle", `Sent=${tg.requests_sent ?? 0} | Blocked=${tg.requests_blocked ?? 0}`, statusBadge(tg._ok ? (tg.running ? "ACTIVE" : "READY") : "UNAVAILABLE"))}
      ${kpiCard("Gateway Mitigation", String((gw.mitigation || {}).blocked_ips_count ?? 0), "Currently blocked source IPs", statusBadge(gw._ok ? "READY" : "UNAVAILABLE"))}
    </div>

    <div class="grid-2">
      <div class="card">
        <div class="card-header">
          <span class="card-title">Autoscaler &amp; Prediction Controls</span>
          ${statusBadge(auto.mode || "UNAVAILABLE")}
        </div>
        <div class="control-list">
          <div class="control-item">
            <button id="ctrl-cycle-btn" class="btn btn-primary" ${sup.trigger_autoscaler_cycle ? "" : "disabled"}>
              Evaluate Scaling
            </button>
            <div class="small muted">Evaluates the latest eligible BiLSTM prediction against the scaling policy.</div>
            ${cycleDisabledReason ? `<div class="small notice-inline-warn">${escapeHtml(cycleDisabledReason)}</div>` : ""}
          </div>
          <div class="control-item">
            <button id="ctrl-pred-btn" class="btn btn-secondary" ${sup.trigger_prediction_run ? "" : "disabled"}>
              Generate Prediction
            </button>
            <div class="small muted">Requests a new prediction using the latest valid 10-bin input window.</div>
            ${predDisabledReason ? `<div class="small notice-inline-warn">${escapeHtml(predDisabledReason)}</div>` : ""}
          </div>
          <div class="control-item">
            <button id="ctrl-mode-btn" class="btn ${dryRun ? "btn-danger" : "btn-primary"}" ${allowLive ? "" : "disabled"}>
              ${dryRun ? "Enable Live Scaling" : "Return to Dry-Run Mode"}
            </button>
            <div class="small muted">Enables actual Kubernetes scaling after explicit operator confirmation.</div>
            ${modeDisabledReason ? `<div class="small notice-inline-warn">${escapeHtml(modeDisabledReason)}</div>` : ""}
          </div>
        </div>
      </div>

      <div class="card">
        <div class="card-header">
          <span class="card-title">Traffic &amp; Mitigation Controls</span>
          ${statusBadge(tg.running ? "ACTIVE" : "INACTIVE")}
        </div>
        <div class="filter-bar" style="margin-bottom:12px;">
          <label class="small muted">Mode:
            <select id="tg-mode">
              <option value="benign">benign (safe HTTP)</option>
              <option value="malicious">malicious (controlled UDP test)</option>
              <option value="mixed">mixed</option>
            </select>
          </label>
          <label class="small muted">Rate (req/s):
            <input id="tg-rate" type="number" min="0.5" max="10" step="0.5" value="2" style="width:74px;" />
          </label>
          <label class="small muted">Duration (s):
            <input id="tg-dur" type="number" min="1" max="60" step="1" value="15" style="width:74px;" />
          </label>
        </div>
        <div class="control-list">
          <div class="control-item">
            <div class="action-row">
              <button id="tg-start-btn" class="btn btn-primary" ${sup.start_stop_traffic ? "" : "disabled"}>Start Traffic Test</button>
              <button id="tg-stop-btn" class="btn btn-danger" ${sup.start_stop_traffic ? "" : "disabled"}>Stop Traffic Test</button>
            </div>
            <div class="small muted">Runs bounded test traffic against ddos-gateway (max 10 req/s, 60s) or stops an active run.</div>
            ${trafficDisabledReason ? `<div class="small notice-inline-warn">${escapeHtml(trafficDisabledReason)}</div>` : ""}
          </div>
          <div class="control-item">
            <button id="gw-clear-btn" class="btn btn-secondary" ${sup.clear_ddos_blocks ? "" : "disabled"}>Clear Blocked Sources</button>
            <div class="small muted">Clears active source IP blocks on the DDoS gateway.</div>
            ${clearDisabledReason ? `<div class="small notice-inline-warn">${escapeHtml(clearDisabledReason)}</div>` : ""}
          </div>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-header">
        <span class="card-title">System Event Timeline (${eventsData.total_count ?? events.length} events)</span>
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
          <input id="ev-type-filter" type="text" placeholder="Filter event type..." value="${escapeHtml(filters.event_type || "")}" />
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

    <details class="details-panel">
      <summary class="small muted">Show Component Logs (${Object.keys(logs).length} services)</summary>
      <div class="grid-2" style="margin-top:10px;">${logBoxes || `<div class="muted small">No logs available.</div>`}</div>
    </details>
  `;

  document.getElementById("ctrl-cycle-btn").onclick = async () => {
    const res = await confirmDialog({
      title: "Evaluate Scaling?",
      body: `Executes POST /api/autoscaler/cycle in current ${auto.mode || "DRY_RUN"} mode.`,
      danger: !dryRun,
    });
    if (!res.confirmed) return;
    try {
      const out = await api.triggerAutoscalerCycle();
      showToast(`Scaling evaluation: ${out.cycle_status || out.proposed_action || "completed"}`);
      await refreshNow();
    } catch (e) {
      showToast(e.message, true);
    }
  };

  document.getElementById("ctrl-pred-btn").onclick = async () => {
    const res = await confirmDialog({
      title: "Generate Prediction?",
      body: "Executes POST /api/prediction/run using the latest valid 10-bin Prometheus window.",
    });
    if (!res.confirmed) return;
    try {
      const out = await api.triggerPredictionRun(false);
      showToast(`Prediction: ${out.status || out.readiness_state || "completed"}`);
      await refreshNow();
    } catch (e) {
      showToast(e.message, true);
    }
  };

  document.getElementById("ctrl-mode-btn").onclick = async () => {
    const nextDryRun = !dryRun;
    const res = await confirmDialog({
      title: nextDryRun ? "Return to Dry-Run Mode?" : "Enable Live Scaling?",
      body: nextDryRun
        ? "Provide the operator Bearer token to confirm returning to DRY_RUN."
        : "WARNING: Enabling LIVE scaling permits OPA-approved cycles to mutate Kubernetes workloads. Enter the operator Bearer token.",
      danger: !nextDryRun,
      extraHtml: `<div style="margin-top:10px;"><label class="small muted">Operator Token:<br><input id="modal-bearer-token" type="password" style="width:100%;margin-top:4px;" placeholder="AUTOSCALER_MODE_TOKEN" /></label></div>`,
    });
    if (!res.confirmed) return;
    try {
      await api.switchAutoscalerMode(nextDryRun, (res.inputs["modal-bearer-token"] || "").trim());
      showToast(`Autoscaler switched to ${nextDryRun ? "DRY_RUN" : "LIVE"}`);
      await refreshNow();
    } catch (e) {
      showToast(e.message, true);
    }
  };

  document.getElementById("tg-start-btn").onclick = async () => {
    const mode = document.getElementById("tg-mode").value;
    const rate = Number(document.getElementById("tg-rate").value);
    const dur = Number(document.getElementById("tg-dur").value);
    const res = await confirmDialog({
      title: `Start ${mode} traffic test?`,
      body: `Sends ${mode} traffic at max ${Math.min(10, rate)} req/s for ${Math.min(60, dur)}s against internal ddos-gateway.`,
      danger: mode !== "benign",
    });
    if (!res.confirmed) return;
    try {
      await api.startTraffic({ mode, rate_per_sec: rate, duration_sec: dur, flood_pps: 100 });
      showToast(`Traffic test started (${mode})`);
      await refreshNow();
    } catch (e) {
      showToast(e.message, true);
    }
  };

  document.getElementById("tg-stop-btn").onclick = async () => {
    try {
      await api.stopTraffic();
      showToast("Traffic test stopped");
      await refreshNow();
    } catch (e) {
      showToast(e.message, true);
    }
  };

  document.getElementById("gw-clear-btn").onclick = async () => {
    const res = await confirmDialog({
      title: "Clear Blocked Sources?",
      body: "Calls POST /api/mitigation/unblock on ddos-gateway-admin.",
    });
    if (!res.confirmed) return;
    try {
      await api.unblockMitigation(null);
      showToast("Cleared blocked sources");
      await refreshNow();
    } catch (e) {
      showToast(e.message, true);
    }
  };

  document.getElementById("ev-apply-btn").onclick = async () => {
    setEventFilters({
      component: document.getElementById("ev-comp-filter").value,
      severity: document.getElementById("ev-sev-filter").value,
      event_type: document.getElementById("ev-type-filter").value.trim(),
    });
    await refreshNow();
  };
}
