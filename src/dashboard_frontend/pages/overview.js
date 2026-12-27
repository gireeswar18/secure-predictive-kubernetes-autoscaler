import { api, escapeHtml, fmtNum, fmtUtc } from "../api.js";
import {
  errorCard,
  kpiCard,
  loadingCard,
  normalizeOpaStatus,
  noticeBox,
  statusBadge,
  summarizeApplicationPods,
} from "../components.js";

function renderPodsSummarySection(podsData) {
  const s = summarizeApplicationPods(podsData);
  if (!s.available) {
    return `
      <div class="card">
        <div class="card-header">
          <span class="card-title">Application &amp; Standby Pods (lstm-experiments)</span>
          ${statusBadge("UNAVAILABLE")}
        </div>
        ${noticeBox(`Kubernetes pod inventory unavailable: ${s.error}`, "warn")}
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
          </tr>
        `
        )
        .join("")
    : `<tr><td colspan="3" class="muted">No application or standby pods found in lstm-experiments.</td></tr>`;

  return `
    <div class="grid-4">
      ${kpiCard(
        "Active Application Pods",
        String(s.activeTotal),
        `Primary: ${s.activePrimary} | Promoted standby: ${s.promotedStandby}`,
        statusBadge(s.activeTotal > 0 ? "ACTIVE" : "UNAVAILABLE")
      )}
      ${kpiCard(
        "Total Standby Pods",
        String(s.totalStandby),
        "Promoted + inactive warm standby",
        statusBadge(s.totalStandby > 0 ? "WARM" : "INACTIVE")
      )}
      ${kpiCard(
        "Promoted Standby Pods",
        String(s.promotedStandby),
        "Serving primary workload traffic",
        statusBadge(s.promotedStandby > 0 ? "ACTIVE" : "INACTIVE")
      )}
      ${kpiCard(
        "Inactive Warm Standby Pods",
        String(s.inactiveWarmStandby),
        "Ready warm pool isolated from traffic",
        statusBadge(s.inactiveWarmStandby > 0 ? "WARM" : "INACTIVE")
      )}
    </div>
    <details class="details-panel" style="margin-top:10px;">
      <summary class="small muted">Show Pod Details (${s.pods.length} pods in lstm-experiments)</summary>
      <div class="table-wrap" style="margin-top:8px;">
        <table>
          <thead><tr><th>Pod Name</th><th>Role</th><th>Readiness</th></tr></thead>
          <tbody>${podRows}</tbody>
        </table>
      </div>
    </details>
  `;
}

function renderHealthGrid(healthData) {
  const services = healthData.services || {};
  const serviceList = [
    ["Kubernetes API", services.kubernetes],
    ["DDoS Gateway", services.ddos_gateway],
    ["DDoS Model", services.ddos_model_service],
    ["Traffic Generator", services.traffic_generator],
    ["BiLSTM Prediction", services.bilstm_prediction_service],
    ["Predictive Autoscaler", services.predictive_autoscaler],
    ["OPA Policy Engine", services.opa_service],
    ["Prometheus", services.prometheus],
    ["Metrics Exporter", services.k8s_metrics_exporter],
  ];

  const cards = serviceList
    .map(([label, svc]) => {
      const s = svc || { status: "UNAVAILABLE" };
      const detail = s.error ? s.error : s.status === "HEALTHY" ? "Reachable" : s.status || "Unavailable";
      return `
        <div class="card card-compact">
          <div class="card-header" style="margin-bottom:4px;">
            <span class="card-title">${escapeHtml(label)}</span>
            ${statusBadge(s.status || "UNAVAILABLE")}
          </div>
          <div class="small muted">${escapeHtml(detail)}</div>
        </div>
      `;
    })
    .join("");

  return `
    ${healthData.overall_status !== "HEALTHY" ? noticeBox("One or more cluster services report degraded or unavailable health.", "warn") : ""}
    <div class="card" style="margin-top:10px;">
      <div class="card-header">
        <span class="card-title">Platform Service Health</span>
        <span class="small muted">Checked ${escapeHtml(fmtUtc(healthData.checked_at_iso))}</span>
      </div>
      <div class="grid-3">${cards}</div>
    </div>
  `;
}

function renderEventsCard(evData) {
  const events = (evData.events || []).slice(0, 6);
  const rows = events.length
    ? events
        .map(
          (ev) => `
          <tr>
            <td class="mono small">${escapeHtml(fmtUtc(ev.timestamp_iso))}</td>
            <td><span class="tag">${escapeHtml(ev.component)}</span></td>
            <td>${statusBadge(ev.severity || "INFO")}</td>
            <td class="small">${escapeHtml(ev.description)}</td>
            <td class="mono small">${escapeHtml(ev.outcome || "-")}</td>
          </tr>
        `
        )
        .join("")
    : `<tr><td colspan="5" class="muted">No recent events recorded across cluster APIs.</td></tr>`;

  return `
    <div class="card">
      <div class="card-header">
        <span class="card-title">Recent System Activity</span>
        <span class="small muted">Latest 6 events</span>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Timestamp</th>
              <th>Component</th>
              <th>Severity</th>
              <th>Description</th>
              <th>Outcome</th>
            </tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
    </div>
  `;
}

export async function renderOverview(root, _unusedData, { signal, isStale }) {
  if (!root.querySelector("#ov-slot-pods")) {
    root.innerHTML = `
      <div id="ov-slot-pods">${loadingCard("Application & Standby Pods")}</div>
      <div class="grid-4">
        <div id="ov-slot-cpu">${loadingCard("Current CPU Utilization")}</div>
        <div id="ov-slot-mem">${loadingCard("Current Memory Utilization")}</div>
        <div id="ov-slot-prediction">${loadingCard("Latest BiLSTM CPU Prediction")}</div>
        <div id="ov-slot-autoscaling">${loadingCard("Proposed Scaling & OPA")}</div>
      </div>
      <div id="ov-slot-health">${loadingCard("Platform Service Health")}</div>
      <div id="ov-slot-events">${loadingCard("Recent System Activity")}</div>
    `;
  }

  const runSlot = async (slotId, title, fetcher, renderer) => {
    const slotEl = root.querySelector(`#${slotId}`);
    if (!slotEl) return;
    const loadOnce = async () => {
      if (!slotEl.innerHTML.trim() || slotEl.dataset.retryClick === "1") {
        slotEl.dataset.retryClick = "0";
        slotEl.innerHTML = loadingCard(title);
      }
      try {
        const res = await fetcher({ signal });
        if (isStale()) return;
        slotEl.innerHTML = renderer(res);
      } catch (err) {
        if (err?.isCancellation || isStale()) return;
        slotEl.innerHTML = errorCard(title, err, `data-retry-slot="${slotId}"`);
        const btn = slotEl.querySelector(`[data-retry-slot="${slotId}"]`);
        if (btn) {
          btn.onclick = () => {
            slotEl.dataset.retryClick = "1";
            loadOnce();
          };
        }
      }
    };
    await loadOnce();
  };

  let overviewPromise = null;
  const getOverviewOnce = (o) => {
    if (!overviewPromise) {
      overviewPromise = api.getOverview(o);
    }
    return overviewPromise;
  };

  await Promise.allSettled([
    runSlot("ov-slot-pods", "Application & Standby Pods", (o) => api.getPods(o), renderPodsSummarySection),

    runSlot("ov-slot-cpu", "Current CPU Utilization", getOverviewOnce, (ov) => {
      const tel = ov.telemetry || {};
      const hasCpu = tel.cpu_util_percent !== null && tel.cpu_util_percent !== undefined;
      return kpiCard(
        "Current CPU Utilization",
        hasCpu ? fmtNum(tel.cpu_util_percent, 2, "%") : "Unavailable",
        hasCpu ? `Observed ${fmtUtc(tel.cpu_timestamp_iso)}` : tel.error || "No current Prometheus sample",
        statusBadge(hasCpu ? "ACTUAL" : "UNAVAILABLE")
      );
    }),

    runSlot("ov-slot-mem", "Current Memory Utilization", getOverviewOnce, (ov) => {
      const tel = ov.telemetry || {};
      const hasMem = tel.mem_util_percent !== null && tel.mem_util_percent !== undefined;
      return kpiCard(
        "Current Memory Utilization",
        hasMem ? fmtNum(tel.mem_util_percent, 2, "%") : "Unavailable",
        hasMem ? `Observed ${fmtUtc(tel.mem_timestamp_iso)}` : tel.error || "No current Prometheus sample",
        statusBadge(hasMem ? "ACTUAL" : "UNAVAILABLE")
      );
    }),

    runSlot("ov-slot-prediction", "Latest BiLSTM CPU Prediction", getOverviewOnce, (ov) => {
      const pred = ov.prediction || {};
      const fresh = pred.freshness || {};
      if (!pred.available) {
        return kpiCard(
          "Latest BiLSTM CPU Prediction",
          "Unavailable",
          pred.error || pred.readiness_state || "No forecast generated yet",
          statusBadge(pred.readiness_state || "UNAVAILABLE")
        );
      }
      const badgeLabel = fresh.is_fresh ? "READY" : "HISTORICAL / STALE";
      return kpiCard(
        "Latest BiLSTM CPU Prediction",
        fmtNum(pred.predicted_cpu_util_percent, 2, "%"),
        `Target: ${fmtUtc(pred.target_timestamp)} | ${fresh.is_fresh ? "Fresh window" : "Stale historical window"}`,
        statusBadge(badgeLabel)
      );
    }),

    runSlot("ov-slot-autoscaling", "Proposed Scaling & OPA", (o) => api.getAutoscaling(o), (autoData) => {
      const st = autoData.status || {};
      const latest = autoData.latest || {};
      const rec = latest.recommendation || {};
      const opaInfo = normalizeOpaStatus(latest.opa_result || st.last_opa_result, latest.reason);
      const rawDecision = rec.decision || st.last_scaling_decision;
      const decision = rawDecision && String(rawDecision).toUpperCase() !== "NONE" ? rawDecision : "NOT EVALUATED";
      const curRep = st.current_replicas ?? autoData.k8s_current_replicas;
      const desRep = st.desired_replicas;
      const repText =
        curRep !== undefined && curRep !== null
          ? ` (${curRep} -> ${desRep !== undefined && desRep !== null ? desRep : "NOT EVALUATED"})`
          : "";
      return `
        <div class="card">
          <div class="card-header">
            <span class="card-title">Scaling &amp; OPA Validation</span>
            ${statusBadge(opaInfo.state)}
          </div>
          <div class="kpi-value mono">${escapeHtml(st._ok ? `${decision}${repText}` : "Unavailable")}</div>
          <div class="kpi-sub">
            OPA: <strong>${escapeHtml(opaInfo.state)}</strong> — ${escapeHtml(opaInfo.explanation)}
          </div>
        </div>
      `;
    }),

    runSlot("ov-slot-health", "Platform Service Health", (o) => api.getHealth(o), renderHealthGrid),

    runSlot("ov-slot-events", "Recent System Activity", (o) => api.getEvents({ limit: 6 }, o), renderEventsCard),
  ]);
}
