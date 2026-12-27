import { api, escapeHtml, fmtNum, fmtUtc } from "../api.js";
import { renderLineChart } from "../charts.js";
import { kpiCard, noticeBox, showToast, statusBadge } from "../components.js";

const formState = {
  mode: "benign",
  rate_per_sec: 2,
  duration_sec: 20,
  flood_pps: 200,
};

function resolveGeneratorStatus(tg) {
  if (!tg || !tg._ok) {
    return { label: "ERROR", badge: "badge-err", detail: tg?._error || "Traffic generator unreachable." };
  }
  if (Number(tg.errors || 0) > 0) {
    return { label: "ERROR", badge: "badge-err", detail: tg.last_error || `Generator reported ${tg.errors} error(s).` };
  }
  if (tg.running) {
    return { label: "RUNNING", badge: "badge-ok", detail: `Active mode: ${tg.mode || "unknown"}` };
  }
  if (tg.stopped_at_iso) {
    return { label: "STOPPED", badge: "badge-info", detail: `Stopped at ${fmtUtc(tg.stopped_at_iso)}` };
  }
  return { label: "IDLE", badge: "badge-unknown", detail: "Ready to start bounded traffic." };
}

function extractPrimaryCpu(mon) {
  const cpu = (mon?.metrics || {}).cpu_util_percent || {};
  const perPodLatest = cpu.per_pod_latest || {};
  const perPodSeries = cpu.per_pod_series || [];

  const primaryPodName =
    Object.keys(perPodLatest).find((name) => name.startsWith("workload-primary")) ||
    (perPodSeries.find((s) => String(s.pod || "").startsWith("workload-primary")) || {}).pod ||
    Object.keys(perPodLatest)[0] ||
    null;

  const currentVal = primaryPodName !== null ? perPodLatest[primaryPodName] : cpu.aggregate_latest;
  const primarySeries = primaryPodName
    ? perPodSeries.filter((s) => s.pod === primaryPodName)
    : perPodSeries;

  const seriesList = primarySeries.length
    ? primarySeries.map((s) => ({
        label: s.pod || "workload-primary",
        color: "#38bdf8",
        points: s.points || [],
      }))
    : (cpu.aggregate_series || []).length
    ? [{ label: "workload-primary (Aggregate)", color: "#38bdf8", points: cpu.aggregate_series }]
    : [];

  return {
    available: Boolean(mon?.prometheus_available && cpu.available && currentVal !== null && currentVal !== undefined),
    podName: primaryPodName,
    currentVal,
    timestampIso: cpu.latest_timestamp_iso || mon?.telemetry_latest_iso,
    error: mon?.prometheus_error || cpu.error,
    seriesList,
  };
}

export async function renderTrafficCpu(root, data, { refreshNow }) {
  const sec = data.security || {};
  const mon = data.monitoring || {};

  const tg = sec.traffic_generator || {};
  const gwStats = sec.gateway_stats || {};
  const cap = gwStats.capture || {};
  const flows = gwStats.flows || {};
  const model = gwStats.model || {};
  const mit = gwStats.mitigation || {};

  const tgOk = Boolean(tg._ok);
  const gwOk = Boolean(gwStats._ok);
  const isRunning = Boolean(tg.running);
  const genStatus = resolveGeneratorStatus(tg);
  const cpuInfo = extractPrimaryCpu(mon);

  const fmtCount = (ok, val) => (ok && val !== undefined && val !== null ? String(val) : "Unavailable");

  root.innerHTML = `
    <div class="grid-4">
      ${kpiCard(
        "Traffic Generator",
        genStatus.label,
        genStatus.detail,
        statusBadge(genStatus.label, genStatus.badge)
      )}
      ${kpiCard(
        "Application CPU",
        cpuInfo.available ? fmtNum(cpuInfo.currentVal, 2, "%") : "Unavailable",
        cpuInfo.podName
          ? `Pod: ${cpuInfo.podName} | ${fmtUtc(cpuInfo.timestampIso)}`
          : cpuInfo.error || "Waiting for Prometheus cpu_util_percent",
        statusBadge(cpuInfo.available ? "ACTUAL" : "UNAVAILABLE")
      )}
      ${kpiCard(
        "Gateway Traffic",
        gwOk
          ? `${fmtCount(gwOk, (gwStats.traffic || {}).requests_accepted_total)} ok / ${fmtCount(gwOk, (gwStats.traffic || {}).requests_rejected_total)} blocked`
          : "Unavailable",
        `Packets captured: ${fmtCount(gwOk, cap.packets_captured_total)} | Flows: ${fmtCount(gwOk, flows.flows_completed_total)}`,
        statusBadge(gwOk ? "HEALTHY" : "UNAVAILABLE")
      )}
      ${kpiCard(
        "Model A & Mitigation",
        gwOk ? `${fmtCount(gwOk, model.benign_total)} benign / ${fmtCount(gwOk, model.attack_total)} attack` : "Unavailable",
        `Blocked source IPs: ${fmtCount(gwOk, mit.blocked_ips_count)}`,
        statusBadge(Number(mit.blocked_ips_count) > 0 ? "BLOCK" : gwOk ? "ALLOW" : "UNAVAILABLE")
      )}
    </div>

    <div class="grid-2">
      <div class="card">
        <div class="card-header">
          <span class="card-title">Traffic Generator Controls (5s Live Refresh)</span>
          ${statusBadge(genStatus.label, genStatus.badge)}
        </div>
        <div class="filter-bar" style="margin-bottom:12px;">
          <label class="small muted">Mode:
            <select id="tc-mode">
              <option value="benign" ${formState.mode === "benign" ? "selected" : ""}>Benign (HTTP via Gateway)</option>
              <option value="malicious" ${formState.mode === "malicious" ? "selected" : ""}>Malicious (UDP Flood Test)</option>
              <option value="mixed" ${formState.mode === "mixed" ? "selected" : ""}>Mixed (HTTP + UDP)</option>
            </select>
          </label>
          <label class="small muted">Rate (req/s):
            <input id="tc-rate" type="number" min="0.5" max="10" step="0.5" value="${escapeHtml(String(formState.rate_per_sec))}" style="width:74px;" />
          </label>
          <label class="small muted">Duration (s):
            <input id="tc-dur" type="number" min="1" max="60" step="1" value="${escapeHtml(String(formState.duration_sec))}" style="width:74px;" />
          </label>
          <label class="small muted">UDP PPS:
            <input id="tc-pps" type="number" min="100" max="1000" step="50" value="${escapeHtml(String(formState.flood_pps))}" style="width:80px;" />
          </label>
        </div>
        <div class="action-row" style="margin-bottom:10px;">
          <button id="tc-start-btn" class="btn btn-primary" ${!tgOk || isRunning ? "disabled" : ""}>
            Start Traffic
          </button>
          <button id="tc-stop-btn" class="btn btn-danger" ${!tgOk || !isRunning ? "disabled" : ""}>
            Stop Traffic
          </button>
        </div>
        ${noticeBox(
          "Benign traffic sends HTTP requests through ddos-gateway to workload-primary (classified BENIGN and forwarded). Malicious traffic sends bounded UDP bursts that Model A classifies as DDOS ATTACK, triggering source-IP blocking.",
          "info"
        )}
        ${tg.last_error ? `<div class="small muted mono" style="margin-top:8px;">Last probe diagnostic: ${escapeHtml(tg.last_error)}</div>` : ""}
      </div>

      <div class="card">
        <div class="card-header">
          <span class="card-title">Live Traffic &amp; Gateway Statistics</span>
          <span class="small muted">Polling every 5s</span>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr><th>Traffic Generator</th><th>Value</th><th>DDoS Gateway</th><th>Value</th></tr>
            </thead>
            <tbody>
              <tr>
                <td>Requests Sent</td>
                <td class="mono">${escapeHtml(fmtCount(tgOk, tg.requests_sent))}</td>
                <td>Packets Captured (eth0)</td>
                <td class="mono">${escapeHtml(fmtCount(gwOk, cap.packets_captured_total))}</td>
              </tr>
              <tr>
                <td>Requests Accepted</td>
                <td class="mono">${escapeHtml(fmtCount(tgOk, tg.requests_accepted))}</td>
                <td>Flows Completed</td>
                <td class="mono">${escapeHtml(fmtCount(gwOk, flows.flows_completed_total))}</td>
              </tr>
              <tr>
                <td>Requests Rejected</td>
                <td class="mono">${escapeHtml(fmtCount(tgOk, tg.requests_rejected))}</td>
                <td>Model A Benign</td>
                <td class="mono">${escapeHtml(fmtCount(gwOk, model.benign_total))}</td>
              </tr>
              <tr>
                <td>UDP Packets Sent</td>
                <td class="mono">${escapeHtml(fmtCount(tgOk, tg.flood_packets_sent))}</td>
                <td>Model A Attack</td>
                <td class="mono">${escapeHtml(fmtCount(gwOk, model.attack_total))}</td>
              </tr>
              <tr>
                <td>Generator Errors</td>
                <td class="mono">${escapeHtml(fmtCount(tgOk, tg.errors))}</td>
                <td>Blocked Source IPs</td>
                <td class="mono">${escapeHtml(fmtCount(gwOk, mit.blocked_ips_count))}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-header">
        <span class="card-title">Live Application CPU Utilization — ${escapeHtml(cpuInfo.podName || "workload-primary")}</span>
        ${statusBadge(cpuInfo.available ? "HEALTHY" : "UNAVAILABLE")}
      </div>
      ${renderLineChart({
        seriesList: cpuInfo.seriesList,
        unit: "%",
        minY: 0,
        thresholds: [
          { value: 50, label: "Scale-Up 50%", color: "#f59e0b" },
          { value: 35, label: "Scale-Down 35%", color: "#818cf8" },
        ],
        emptyMessage: cpuInfo.error || "Waiting for Prometheus cpu_util_percent samples...",
      })}
    </div>
  `;

  const modeEl = document.getElementById("tc-mode");
  const rateEl = document.getElementById("tc-rate");
  const durEl = document.getElementById("tc-dur");
  const ppsEl = document.getElementById("tc-pps");

  if (modeEl) modeEl.onchange = () => { formState.mode = modeEl.value; };
  if (rateEl) rateEl.onchange = () => { formState.rate_per_sec = Number(rateEl.value); };
  if (durEl) durEl.onchange = () => { formState.duration_sec = Number(durEl.value); };
  if (ppsEl) ppsEl.onchange = () => { formState.flood_pps = Number(ppsEl.value); };

  const startBtn = document.getElementById("tc-start-btn");
  if (startBtn) {
    startBtn.onclick = async () => {
      const mode = modeEl ? modeEl.value : formState.mode;
      const rate_per_sec = Number(rateEl ? rateEl.value : formState.rate_per_sec);
      const duration_sec = Number(durEl ? durEl.value : formState.duration_sec);
      const flood_pps = Number(ppsEl ? ppsEl.value : formState.flood_pps);
      formState.mode = mode;
      formState.rate_per_sec = rate_per_sec;
      formState.duration_sec = duration_sec;
      formState.flood_pps = flood_pps;

      startBtn.disabled = true;
      try {
        await api.startTraffic({ mode, rate_per_sec, duration_sec, flood_pps });
        showToast(`Started ${mode} traffic (${rate_per_sec} req/s for ${duration_sec}s)`);
        await refreshNow();
      } catch (err) {
        showToast(err.message, true);
        startBtn.disabled = false;
      }
    };
  }

  const stopBtn = document.getElementById("tc-stop-btn");
  if (stopBtn) {
    stopBtn.onclick = async () => {
      stopBtn.disabled = true;
      try {
        await api.stopTraffic();
        showToast("Traffic generator stopped");
        await refreshNow();
      } catch (err) {
        showToast(err.message, true);
        stopBtn.disabled = false;
      }
    };
  }
}
