import { api, escapeHtml, fmtNum, fmtUtc } from "../api.js";
import { confirmDialog, kpiCard, noticeBox, showToast, statusBadge } from "../components.js";

let expandedFlowId = null;

export async function renderSecurity(root, data, { refreshNow }) {
  const gwHealth = data.gateway_health || {};
  const stats = data.gateway_stats || {};
  const flows = stats.flows || {};
  const modelStats = stats.model || {};
  const mit = stats.mitigation || {};
  const traffic = stats.traffic || {};
  const capture = stats.capture || {};
  const modelHealth = (data.model_health || {}).model || {};
  const tg = data.traffic_generator || {};
  const events = data.recent_events || [];
  const activeFlows = data.active_flows || [];
  const blockedFlows = data.blocked_flows || [];
  const blockedIps = data.blocked_ips || [];
  const attackWindows = data.attack_windows || {};
  const netpols = data.network_policies || [];

  const gwOk = Boolean(gwHealth._ok);
  const statsOk = Boolean(stats._ok);
  const completed = flows.flows_completed_total;
  const benign = modelStats.benign_total;
  const attack = modelStats.attack_total;
  const flowBlocks = mit.flow_blocks_total ?? blockedFlows.length;
  const ipBlocks = mit.source_ip_blocks_total ?? blockedIps.length;
  const lastProb = stats.last_attack_probability;
  const accepted = traffic.requests_accepted_total ?? traffic.forwarded_requests_total;
  const rejected = traffic.requests_rejected_total;
  const fmtCounter = (v) => (v !== undefined && v !== null ? String(v) : "Unavailable");

  const selectedEvent = events.find((e) => String(e.flow_id) === String(expandedFlowId)) || null;

  const eventRows = events.length
    ? events
        .slice(0, 40)
        .map(
          (ev) => `
          <tr>
            <td class="mono small">${escapeHtml(fmtUtc(ev.timestamp_iso))}</td>
            <td class="mono small">${escapeHtml(ev.flow_id || "-")}</td>
            <td class="mono small">${escapeHtml(`${ev.src_ip || "?"}:${ev.src_port ?? "?"} -> ${ev.dst_ip || "?"}:${ev.dst_port ?? "?"} (${ev.protocol || "?"})`)}</td>
            <td class="mono small">${escapeHtml(`${ev.fwd_packets ?? "?"}/${ev.bwd_packets ?? "?"}`)}</td>
            <td>${statusBadge(ev.prediction || "UNKNOWN")}</td>
            <td class="mono">${fmtNum(ev.attack_probability, 4)}</td>
            <td>${statusBadge(ev.mitigation_action || "NONE")}</td>
            <td>
              <button class="btn btn-secondary small inspect-flow-btn" data-flow="${escapeHtml(ev.flow_id || "")}">
                ${String(expandedFlowId) === String(ev.flow_id) ? "Hide 14" : "14 Features"}
              </button>
            </td>
          </tr>
        `
        )
        .join("")
    : `<tr><td colspan="8" class="muted">No completed DDoS flow classification events recorded yet.</td></tr>`;

  const featureBox = selectedEvent
    ? `
      <div class="card">
        <div class="card-header">
          <span class="card-title">Model A 14-Feature Vector & Decision Split — ${escapeHtml(selectedEvent.flow_id)}</span>
          ${statusBadge(selectedEvent.prediction || "UNKNOWN")}
        </div>
        <div class="small muted" style="margin-bottom:8px;">
          Flow Mitigation: <span class="mono">${escapeHtml(selectedEvent.flow_mitigation_action || "-")}</span> |
          Source-IP Mitigation: <span class="mono">${escapeHtml(selectedEvent.source_ip_mitigation_action || "-")}</span> |
          Duration: <span class="mono">${fmtNum(selectedEvent.duration_us, 0, " us")}</span>
        </div>
        <pre class="code-box mono">${escapeHtml(JSON.stringify(selectedEvent.features || {}, null, 2))}</pre>
      </div>
    `
    : "";

  const blockedIpRows = blockedIps.length
    ? blockedIps
        .map(
          (b) => `
          <tr>
            <td class="mono">${escapeHtml(b.src_ip || b.ip || JSON.stringify(b))}</td>
            <td class="mono small">${escapeHtml(b.reason || "-")}</td>
            <td class="mono small">${escapeHtml(fmtUtc(b.blocked_until_iso || b.expires_at_iso))}</td>
            <td>
              <button class="btn btn-secondary small unblock-ip-btn" data-ip="${escapeHtml(b.src_ip || b.ip || "")}">Unblock</button>
            </td>
          </tr>
        `
        )
        .join("")
    : `<tr><td colspan="4" class="muted">No source IPs currently blocked.</td></tr>`;

  const netpolRows = netpols.length
    ? netpols
        .map(
          (np) => `
          <tr>
            <td class="mono small">${escapeHtml(np.namespace)}</td>
            <td class="mono small">${escapeHtml(np.name)}</td>
            <td class="mono small">${escapeHtml(JSON.stringify(np.pod_selector || {}))}</td>
            <td class="mono small">${escapeHtml((np.policy_types || []).join(", "))}</td>
          </tr>
        `
        )
        .join("")
    : `<tr><td colspan="4" class="muted">No NetworkPolicies reported.</td></tr>`;

  root.innerHTML = `
    <div class="grid-4">
      ${kpiCard(
        "DDoS Gateway",
        gwOk ? (gwHealth.capture_running ? "Capturing" : "Idle") : "Unavailable",
        `Interface: ${capture.interface || "Unavailable"} | Packets captured: ${fmtCounter(capture.packets_captured_total)}`,
        statusBadge(gwOk ? "HEALTHY" : "UNAVAILABLE")
      )}
      ${kpiCard(
        "Completed Flows",
        statsOk ? fmtCounter(completed) : "Unavailable",
        `Active tracked: ${activeFlows.length} | Benign: ${fmtCounter(benign)} | Attack: ${fmtCounter(attack)}`,
        statusBadge(gwOk ? "ACTIVE" : "UNAVAILABLE")
      )}
      ${kpiCard(
        "Blocks & Sliding Windows",
        statsOk ? `${fmtCounter(flowBlocks)} flows / ${fmtCounter(ipBlocks)} IPs` : "Unavailable",
        `Tracked attack windows: ${Object.keys(attackWindows).length} | Last attack p: ${fmtNum(lastProb, 4)}`,
        statusBadge(Number(ipBlocks) > 0 ? "BLOCK" : "ALLOW")
      )}
      ${kpiCard(
        "Forwarded HTTP vs Rejected",
        statsOk && accepted !== undefined && accepted !== null && rejected !== undefined && rejected !== null
          ? `${accepted} ok / ${rejected} blocked`
          : "Unavailable",
        `Model A threshold: ${fmtNum(modelHealth.threshold, 2)} | Features: ${fmtCounter(modelHealth.feature_count)}`,
        statusBadge((data.model_health || {})._ok ? "HEALTHY" : "UNAVAILABLE")
      )}
    </div>

    <div class="card">
      <div class="card-header">
        <span class="card-title">Mitigation Architecture & Operator Controls</span>
        <div class="action-row">
          <button id="unblock-all-btn" class="btn btn-secondary" ${gwOk ? "" : "disabled"}>Clear Blocked IPs</button>
          <button class="btn" disabled title="No backend API exists to inject manual allowlist or blocklist overrides.">Manual Allowlist / Blocklist (Unavailable)</button>
        </div>
      </div>
      ${noticeBox(
        "Gateway enforces CIC-DDoS2019 14-feature flow classification (threshold 0.50) with separated flow-level blocking and sliding-window source-IP blocking. Artificial allowlist/blocklist injection has no backend endpoint and stays disabled.",
        "info"
      )}
      <div class="small muted mono" style="margin-top:8px;">
        Traffic generator status: running=${tg.running ?? "?"} | mode=${tg.mode || "idle"} | sent=${tg.requests_sent ?? 0} | forwarded_2xx=${tg.requests_ok ?? 0} | blocked_403=${tg.requests_blocked ?? 0} | errors=${tg.errors ?? 0}
      </div>
    </div>

    ${featureBox}

    <div class="grid-2">
      <div class="card">
        <div class="card-header">
          <span class="card-title">Blocked Source IPs & Expiry (${blockedIps.length})</span>
        </div>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Source IP</th><th>Reason</th><th>Expires (IST)</th><th>Action</th></tr></thead>
            <tbody>${blockedIpRows}</tbody>
          </table>
        </div>
      </div>
      <div class="card">
        <div class="card-header">
          <span class="card-title">Kubernetes NetworkPolicies (No-Bypass Enforcement)</span>
        </div>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Namespace</th><th>Policy</th><th>Pod Selector</th><th>Types</th></tr></thead>
            <tbody>${netpolRows}</tbody>
          </table>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-header">
        <span class="card-title">Recent Flow Detections & Decisions</span>
        <span class="small muted">Active flows: ${activeFlows.length} | Blocked flows tracked: ${blockedFlows.length}</span>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Timestamp</th>
              <th>Flow ID</th>
              <th>Five-Tuple</th>
              <th>Fwd/Bwd Pkts</th>
              <th>Model A Class</th>
              <th>Attack Prob</th>
              <th>Mitigation</th>
              <th>Inspect</th>
            </tr>
          </thead>
          <tbody>${eventRows}</tbody>
        </table>
      </div>
    </div>
  `;

  root.querySelectorAll(".inspect-flow-btn").forEach((btn) => {
    btn.onclick = () => {
      const fid = btn.dataset.flow;
      expandedFlowId = expandedFlowId === fid ? null : fid;
      renderSecurity(root, data, { refreshNow });
    };
  });

  const runUnblock = async (srcIp = null) => {
    const res = await confirmDialog({
      title: srcIp ? `Unblock IP ${srcIp}?` : "Clear all blocked source IPs?",
      body: "This calls POST /api/mitigation/unblock on ddos-gateway-admin. Flow classification remains active.",
    });
    if (!res.confirmed) return;
    try {
      await api.unblockMitigation(srcIp);
      showToast(srcIp ? `Unblocked ${srcIp}` : "Cleared mitigation blocklist");
      await refreshNow();
    } catch (err) {
      showToast(err.message, true);
    }
  };

  const clrBtn = document.getElementById("unblock-all-btn");
  if (clrBtn) clrBtn.onclick = () => runUnblock(null);
  root.querySelectorAll(".unblock-ip-btn").forEach((btn) => {
    btn.onclick = () => runUnblock(btn.dataset.ip || null);
  });
}
