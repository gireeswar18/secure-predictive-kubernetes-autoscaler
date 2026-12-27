import { api, escapeHtml, fmtIstTime, fmtNum, fmtUtc } from "../api.js";
import { renderLineChart } from "../charts.js";
import { confirmDialog, kpiCard, noticeBox, showToast, statusBadge } from "../components.js";

export async function renderPredictions(root, data, { refreshNow }) {
  const health = data.health || {};
  const status = data.status || {};
  const latest = data.latest || {};
  const freshness = data.freshness || {};
  const sched = status.rolling_scheduler || {};
  const history = [...(data.history || [])].sort(
    (a, b) => new Date(b.prediction_timestamp || 0).getTime() - new Date(a.prediction_timestamp || 0).getTime()
  );
  const win = latest.input_window || {};
  const bins = status.bin_statuses || [];
  const chartPts = [...(data.chart_series || [])].sort((a, b) => a.t - b.t);

  const observedSeries = chartPts.map((p) => ({ t: p.t, iso: p.iso, v: p.observed_cpu }));
  const predictedSeries = chartPts.map((p) => ({ t: p.t, iso: p.iso, v: p.predicted_cpu }));

  const binRows = bins.length
    ? bins
        .map(
          (b) => `
          <tr>
            <td class="mono small">${escapeHtml(fmtUtc(b.timestamp_iso || b.bin_end_iso))}</td>
            <td>${statusBadge(b.complete ? "READY" : b.error && String(b.error).includes("unique scrapes") ? "INCOMPLETE" : "UNAVAILABLE")}</td>
            <td class="mono small">${escapeHtml(String(b.min_scrape_count_15m ?? b.scrape_count ?? "-"))}</td>
            <td class="small muted">${escapeHtml(b.error || b.reason || "-")}</td>
          </tr>
        `
        )
        .join("")
    : `<tr><td colspan="4" class="muted">No bin status breakdown reported by prediction service.</td></tr>`;

  const winMon = data.input_window_monitor || {};
  const slots = winMon.slots || [];
  const curBin = winMon.current_collecting_bin || null;
  const recoveredHist = status.persisted_historical_window || {};

  const slotColorClass = (color) => {
    const c = String(color || "GREY").toUpperCase();
    if (c === "GREEN") return "bin-green";
    if (c === "YELLOW") return "bin-yellow";
    if (c === "RED") return "bin-red";
    return "bin-grey";
  };

  const slotBadgeClass = (color) => {
    const c = String(color || "GREY").toUpperCase();
    if (c === "GREEN") return "badge-ok";
    if (c === "YELLOW") return "badge-warn";
    if (c === "RED") return "badge-err";
    return "badge-unknown";
  };

  const renderSlotCard = (s) => {
    const req = Number(s.required_scrapes || 50);
    const rec = s.scrapes_received !== null && s.scrapes_received !== undefined ? Number(s.scrapes_received) : null;
    const pct = rec !== null ? Math.max(0, Math.min(100, Math.round((rec / req) * 100))) : 0;
    return `
      <div class="bin-slot ${slotColorClass(s.status_color)}">
        <div class="bin-slot-top">
          <span class="mono small"><strong>Bin ${escapeHtml(String(s.bin_number))}</strong></span>
          ${statusBadge(s.status_label || s.status_color, slotBadgeClass(s.status_color))}
        </div>
        <div class="mono small muted">${escapeHtml(fmtIstTime(s.start_iso))} - ${escapeHtml(fmtIstTime(s.end_iso))} IST</div>
        <div class="mono small">Scrapes: <strong>${rec !== null ? escapeHtml(String(rec)) : "Unavailable"}</strong> / ${escapeHtml(String(req))}</div>
        <div class="bin-bar"><div class="bin-bar-fill" style="width:${pct}%"></div></div>
        <div class="small muted">${escapeHtml(s.source_kind === "FRESH" ? "Fresh post-restart" : s.error ? s.error.slice(0, 68) : "Waiting")}</div>
      </div>
    `;
  };

  const slotsHtml = slots.length
    ? `<div class="bin-grid">${slots.map(renderSlotCard).join("")}</div>`
    : `<div class="notice notice-warn">BiLSTM bin slots unavailable (${escapeHtml(status._error || "prediction service unreachable")}).</div>`;

  const curScrapesTxt = curBin
    ? `${curBin.scrapes_received !== null && curBin.scrapes_received !== undefined ? curBin.scrapes_received : "Unavailable"} / ${curBin.required_scrapes}`
    : "Unavailable";

  const formatDurationHms = (totalSec) => {
    const hrs = Math.floor(totalSec / 3600);
    const mins = Math.floor((totalSec % 3600) / 60);
    const secs = totalSec % 60;
    return [hrs, mins, secs].map((n) => String(n).padStart(2, "0")).join(":");
  };

  const renderTelemetryCountdownBanner = () => {
    const required = Number(winMon.required_bins ?? status.required_bins ?? 10);
    const rawCompleted = winMon.completed_bins ?? status.complete_bins_available;
    const telemetryAvailable =
      Boolean(status && status._ok !== false) &&
      status.prometheus_available !== false &&
      status.readiness_state !== "PROMETHEUS_UNAVAILABLE" &&
      status.readiness_state !== "MODEL_LOAD_ERROR" &&
      rawCompleted !== null &&
      rawCompleted !== undefined;

    if (!telemetryAvailable) {
      return `
        <div class="notice notice-warn" id="telemetry-countdown-banner" style="margin-top:10px;display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">
          <span><strong>Telemetry Collection Countdown:</strong> Required: ${escapeHtml(String(required))} bins | Consecutive complete: Unavailable</span>
          ${statusBadge("WAITING FOR TELEMETRY", "badge-warn")}
        </div>
      `;
    }

    const completed = Math.max(0, Math.min(required, Number(rawCompleted)));
    const remaining = Math.max(0, required - completed);

    if (remaining === 0) {
      return `
        <div class="notice notice-info" id="telemetry-countdown-banner" style="margin-top:10px;display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">
          <span><strong>Telemetry Collection Countdown:</strong> ${escapeHtml(String(completed))}/${escapeHtml(String(required))} consecutive bins complete | Remaining: 0</span>
          ${statusBadge("READY", "badge-ok")}
        </div>
      `;
    }

    const remainingHms = formatDurationHms(remaining * 900);
    return `
      <div class="notice notice-info" id="telemetry-countdown-banner" style="margin-top:10px;display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">
        <span>
          <strong>Telemetry Collection Countdown:</strong>
          Required: <span class="mono">${escapeHtml(String(required))}</span> |
          Completed: <span class="mono">${escapeHtml(String(completed))}</span> |
          Remaining: <span class="mono">${escapeHtml(String(remaining))}</span> |
          Estimated time remaining: <strong class="mono">${escapeHtml(remainingHms)}</strong>
        </span>
        ${statusBadge(`${completed}/${required} BINS (${remainingHms} REMAINING)`, "badge-info")}
      </div>
    `;
  };

  const inputWindowSection = `
    <div class="card">
      <div class="card-header">
        <span class="card-title">BiLSTM Input Window (${escapeHtml(String(winMon.completed_bins ?? status.complete_bins_available ?? 0))}/${escapeHtml(String(winMon.required_bins ?? 10))} bins complete)</span>
        <div class="action-row">
          ${winMon.gap_detected ? statusBadge("GAP DETECTED", "badge-err") : ""}
          ${statusBadge(winMon.readiness_state || status.readiness_state || "UNAVAILABLE")}
        </div>
      </div>

      <div class="bin-summary-grid">
        <div class="pipeline-step">
          <div class="small muted">Current Collecting Bin</div>
          <div class="mono small" style="margin:3px 0;">${curBin ? `${escapeHtml(fmtUtc(curBin.start_iso))} -> ${escapeHtml(fmtUtc(curBin.end_iso))}` : "Unavailable"}</div>
          <div>${curBin ? statusBadge(`${curBin.status_label} (${curScrapesTxt})`, slotBadgeClass(curBin.status_color)) : statusBadge("UNAVAILABLE")}</div>
        </div>
        <div class="pipeline-step">
          <div class="small muted">Latest Valid Observation & Next Boundary</div>
          <div class="mono small" style="margin:3px 0;">Latest valid: ${escapeHtml(fmtUtc(winMon.latest_observation_timestamp || status.latest_observation_timestamp))}</div>
          <div class="mono small">Next expected: ${escapeHtml(fmtUtc(winMon.next_expected_bin_iso || status.next_expected_bin_iso))}</div>
        </div>
        <div class="pipeline-step">
          <div class="small muted">Latest Prediction & Freshness</div>
          <div class="mono small" style="margin:3px 0;">CPU: ${fmtNum(latest.predicted_cpu_util_percent, 2, "%")} -> ${escapeHtml(fmtUtc(latest.target_timestamp))}</div>
          <div>${statusBadge(latest.available ? (freshness.is_fresh ? "FRESH / ELIGIBLE" : "HISTORICAL / STALE") : "UNAVAILABLE")}</div>
        </div>
      </div>

      <div class="chart-legend" style="margin-top:0;">
        <span><span class="legend-dot" style="background:var(--emerald)"></span>GREEN: Complete (&ge;50 scrapes)</span>
        <span><span class="legend-dot" style="background:var(--amber)"></span>YELLOW: Collecting (&lt;50 scrapes)</span>
        <span><span class="legend-dot" style="background:#64748b"></span>GREY: Not started / no data</span>
        <span><span class="legend-dot" style="background:var(--rose)"></span>RED: Invalid / missing / gap</span>
      </div>

      ${renderTelemetryCountdownBanner()}

      ${slotsHtml}

      ${
        recoveredHist?.available && Number(winMon.completed_bins ?? 0) < 10
          ? `<div class="notice notice-info" style="margin-top:10px;">
               <strong>Recovered Historical Window (Stale, Not Fresh Post-Restart):</strong>
               ${escapeHtml(fmtUtc(recoveredHist.window_start_iso))} .. ${escapeHtml(fmtUtc(recoveredHist.window_end_iso))}
               (Target: ${escapeHtml(fmtUtc(recoveredHist.target_timestamp))}) — kept strictly separate from fresh post-restart bins above.
             </div>`
          : ""
      }
    </div>
  `;

  const histRows = history.length
    ? history
        .slice(0, 30)
        .map(
          (h) => `
          <tr>
            <td class="mono small">${escapeHtml(fmtUtc(h.prediction_timestamp))}</td>
            <td class="mono small">${escapeHtml(fmtUtc(h.target_timestamp))}</td>
            <td class="mono">${fmtNum(h.last_observed_cpu_util_percent, 2, "%")}</td>
            <td class="mono">${fmtNum(h.predicted_cpu_util_percent, 2, "%")}</td>
            <td class="mono small">${fmtNum(h.inference_latency_ms, 2, " ms")}</td>
            <td>${statusBadge(h.status || "READY")}</td>
          </tr>
        `
        )
        .join("")
    : `<tr><td colspan="6" class="muted">No BiLSTM prediction history generated yet.</td></tr>`;

  const isRecoveredStale = Boolean(latest.available && !freshness.is_fresh);
  const readinessBanner = [
    data.transient_warning ? noticeBox(data.transient_warning, "warn") : "",
    status.readiness_state && status.readiness_state !== "READY"
      ? noticeBox(
          `Post-gap readiness state: ${status.readiness_state} (${status.complete_bins_available ?? 0}/${status.required_bins ?? 10} complete 15-minute bins). ${status.detail || ""}`,
          "warn"
        )
      : "",
    isRecoveredStale
      ? noticeBox(
          `Displayed forecast is HISTORICAL / STALE (${freshness.stale_reason || `age ${fmtNum(freshness.age_sec, 0, "s")}`}) from window ${fmtUtc(recoveredHist.window_start_iso || win.window_start_iso)}..${fmtUtc(recoveredHist.window_end_iso || win.window_end_iso)}. Predictive autoscaler fails closed until a fresh post-gap 10-bin window completes.`,
          "info"
        )
      : "",
  ]
    .filter(Boolean)
    .join("");

  root.innerHTML = `
    ${readinessBanner}
    <div class="grid-4">
      ${kpiCard(
        "Readiness State",
        status.readiness_state || (health._ok ? "UNKNOWN" : "UNAVAILABLE"),
        `Bins: ${status.complete_bins_available ?? "?"} / ${status.required_bins ?? 10} | Features: ${status.feature_count ?? 6}`,
        statusBadge(status.readiness_state || "UNAVAILABLE")
      )}
      ${kpiCard(
        latest.available && !freshness.is_fresh ? "Predicted CPU (Historical)" : "Predicted CPU (+15m)",
        fmtNum(latest.predicted_cpu_util_percent, 2, "%"),
        `Target: ${fmtUtc(latest.target_timestamp)} | Source: ${latest.trigger_source || "rolling"}`,
        statusBadge(latest.available ? (freshness.is_fresh ? "READY" : "HISTORICAL / STALE") : "UNAVAILABLE")
      )}
      ${kpiCard(
        "Last Observed CPU",
        fmtNum(latest.last_observed_cpu_util_percent, 2, "%"),
        `Generated: ${fmtUtc(latest.prediction_timestamp)} | Window end: ${fmtUtc(win.window_end_iso)}`,
        statusBadge(latest.available ? (freshness.is_fresh ? "ACTUAL" : "HISTORICAL / STALE") : "UNAVAILABLE")
      )}
      ${kpiCard(
        "Model & Latency",
        status.model_tag || "Unavailable",
        `Checkpoint: ${status.checkpoint_loaded ? "loaded" : "not loaded"} | Latency: ${fmtNum(latest.inference_latency_ms, 2, " ms")}`,
        statusBadge(status.checkpoint_loaded ? "HEALTHY" : "UNAVAILABLE")
      )}
    </div>

    ${inputWindowSection}

    <div class="card">
      <div class="card-header">
        <span class="card-title">Observed Window CPU vs BiLSTM Forecast</span>
        <div class="action-row">
          <button id="run-prediction-btn" class="btn btn-primary" ${health._ok ? "" : "disabled"}>Run Prediction Cycle</button>
        </div>
      </div>
      ${renderLineChart({
        seriesList: [
          { label: "Observed Window CPU (%)", color: "#38bdf8", showDots: true, points: observedSeries },
          { label: "BiLSTM Forecast (%)", color: "#fbbf24", dashed: true, showDots: true, points: predictedSeries },
        ],
        unit: "%",
        minY: 0,
        thresholds: [
          { value: 50, label: "Scale-Up 50%", color: "#f59e0b" },
          { value: 35, label: "Scale-Down 35%", color: "#818cf8" },
        ],
        emptyMessage: "Waiting for 10 complete 15-minute telemetry bins before a valid BiLSTM window can be plotted.",
      })}
      <div class="small muted mono" style="margin-top:8px;">
        Window: ${fmtUtc(win.window_start_iso)} -> ${fmtUtc(win.window_end_iso)} |
        Scheduler enabled=${sched.enabled ?? "?"} | alive=${sched.thread_alive ?? "?"} | poll=${sched.poll_seconds ?? "?"}s | last_error=${sched.last_error || "none"}
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <div class="card-header"><span class="card-title">Recent Rolling-Window Bins</span></div>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Bin End (IST)</th><th>State</th><th>Scrapes</th><th>Detail</th></tr></thead>
            <tbody>${binRows}</tbody>
          </table>
        </div>
      </div>
      <div class="card">
        <div class="card-header"><span class="card-title">Prediction History (${history.length})</span></div>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Predicted At</th><th>Target (+15m)</th><th>Last Obs</th><th>Predicted</th><th>Latency</th><th>Status</th></tr></thead>
            <tbody>${histRows}</tbody>
          </table>
        </div>
      </div>
    </div>
  `;

  const runBtn = document.getElementById("run-prediction-btn");
  if (runBtn) {
    runBtn.onclick = async () => {
      const res = await confirmDialog({
        title: "Trigger BiLSTM Prediction Cycle?",
        body: "Calls POST /api/prediction/run using actual Prometheus telemetry only. Never fabricates missing bins or mutates workloads.",
      });
      if (!res.confirmed) return;
      try {
        const out = await api.triggerPredictionRun(false);
        showToast(`Prediction response: ${out.status || out.readiness_state || "completed"}`);
        await refreshNow();
      } catch (err) {
        showToast(err.message, true);
      }
    };
  }
}
