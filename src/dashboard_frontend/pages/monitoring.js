import { escapeHtml, fmtBytesPerSec, fmtNum, fmtUtc } from "../api.js";
import { renderLineChart } from "../charts.js";
import { kpiCard, noticeBox, statusBadge } from "../components.js";

const RANGES = ["30m", "1h", "3h", "6h", "24h"];
const POD_COLORS = ["#38bdf8", "#a78bfa", "#34d399", "#fbbf24", "#fb7185"];

export async function renderMonitoring(root, data, { state, setRange, refreshNow }) {
  const metrics = data.metrics || {};
  const cpu = metrics.cpu_util_percent || {};
  const mem = metrics.mem_util_percent || {};
  const netIn = metrics.net_in_bps || {};
  const netOut = metrics.net_out_bps || {};
  const diskR = metrics.disk_read_bytes_per_sec || {};
  const diskW = metrics.disk_write_bytes_per_sec || {};
  const tsdb = data.tsdb_head || {};
  const targets = data.targets || [];
  const nodeMs = data.node_metrics_server || {};

  const rangeButtons = RANGES.map(
    (rk) =>
      `<button class="btn ${state.monitoringRange === rk ? "btn-primary" : "btn-secondary"} range-btn" data-range="${rk}">${rk}</button>`
  ).join("");

  const buildMetricSeries = (metricObj, labelPrefix, aggColor, dashedAgg = false) => {
    const out = [];
    if ((metricObj.aggregate_series || []).length > 0) {
      out.push({
        label: `${labelPrefix} Aggregate`,
        color: aggColor,
        dashed: dashedAgg,
        points: metricObj.aggregate_series,
      });
    }
    (metricObj.per_pod_series || []).forEach((ps, idx) => {
      out.push({
        label: ps.pod,
        color: POD_COLORS[(idx + 1) % POD_COLORS.length],
        dashed: true,
        points: ps.points,
      });
    });
    return out;
  };

  const perPodTable = Object.entries(cpu.per_pod_latest || {}).map(([pod, val]) => {
    const mVal = (mem.per_pod_latest || {})[pod];
    const niVal = (netIn.per_pod_latest || {})[pod];
    const noVal = (netOut.per_pod_latest || {})[pod];
    const drVal = (diskR.per_pod_latest || {})[pod];
    const dwVal = (diskW.per_pod_latest || {})[pod];
    return `
      <tr>
        <td class="mono small">${escapeHtml(pod)}</td>
        <td class="mono">${fmtNum(val, 2, "%")}</td>
        <td class="mono">${fmtNum(mVal, 2, "%")}</td>
        <td class="mono small">${fmtBytesPerSec(niVal)}</td>
        <td class="mono small">${fmtBytesPerSec(noVal)}</td>
        <td class="mono small">${fmtBytesPerSec(drVal)} / ${fmtBytesPerSec(dwVal)}</td>
      </tr>
    `;
  });

  const targetRows = targets.length
    ? targets
        .map(
          (t) => `
          <tr>
            <td class="mono small">${escapeHtml(t.job || "-")}</td>
            <td class="mono small">${escapeHtml(t.pod || t.scrape_url || "-")}</td>
            <td>${statusBadge((t.health || "unknown").toUpperCase() === "UP" ? "HEALTHY" : "UNAVAILABLE")}</td>
            <td class="mono small">${escapeHtml(fmtUtc(t.last_scrape))}</td>
            <td class="small muted">${escapeHtml(t.last_error || "-")}</td>
          </tr>
        `
        )
        .join("")
    : `<tr><td colspan="5" class="muted">No active Prometheus scrape targets reported.</td></tr>`;

  const nodeSection = nodeMs.available && (nodeMs.nodes || []).length
    ? nodeMs.nodes
        .map(
          (n) =>
            `<span class="tag">${escapeHtml(n.name)}: CPU ${fmtNum(n.cpu_millicores, 0, "m")} (${fmtNum(n.cpu_percent, 0, "%")}) | Mem ${fmtNum(n.memory_mib, 0, "Mi")} (${fmtNum(n.memory_percent, 0, "%")})</span>`
        )
        .join(" ")
    : `<span class="muted small">metrics-server node telemetry unavailable (${escapeHtml(nodeMs.error || "not ready")})</span>`;

  root.innerHTML = `
    <div class="card">
      <div class="card-header">
        <span class="card-title">Prometheus Telemetry Window (${escapeHtml(data.range)}, step=${escapeHtml(String(data.step_sec))}s)</span>
        <div class="action-row">${rangeButtons}</div>
      </div>
      <div class="small muted mono">
        Prometheus: ${data.prometheus_available ? "CONNECTED" : "UNAVAILABLE"} |
        Latest sample: ${fmtUtc(data.telemetry_latest_iso)} (age ${fmtNum(data.telemetry_age_sec, 1, "s")}) |
        Exporter active pods: ${data.active_pods_exporter_count ?? "?"} |
        TSDB series: ${tsdb.numSeries ?? "?"} | chunks: ${tsdb.chunkCount ?? "?"}
      </div>
      <div style="margin-top:8px;">
        <span class="small muted">Prometheus node-exporter (optional): </span>
        ${data.node_prometheus_available ? statusBadge("HEALTHY") : statusBadge("OPTIONAL / NOT DEPLOYED", "badge-info")}
        <span class="small muted" style="margin-left:10px;">Kubernetes metrics-server:</span> ${nodeSection}
      </div>
    </div>

    ${!data.prometheus_available ? noticeBox(`Prometheus unavailable: ${data.prometheus_error || "connection failed"}`, "err") : ""}

    <div class="grid-4">
      ${kpiCard("CPU Utilization (Agg)", fmtNum(cpu.aggregate_latest, 2, "%"), `Updated: ${fmtUtc(cpu.latest_timestamp_iso)}`, statusBadge(cpu.available ? "HEALTHY" : "UNAVAILABLE"))}
      ${kpiCard("Memory Utilization (Agg)", fmtNum(mem.aggregate_latest, 2, "%"), `Updated: ${fmtUtc(mem.latest_timestamp_iso)}`, statusBadge(mem.available ? "HEALTHY" : "UNAVAILABLE"))}
      ${kpiCard("Network In / Out", `${fmtBytesPerSec(netIn.aggregate_latest)} / ${fmtBytesPerSec(netOut.aggregate_latest)}`, `Bytes per second`, statusBadge(netIn.available ? "HEALTHY" : "UNAVAILABLE"))}
      ${kpiCard("Disk Read / Write", `${fmtBytesPerSec(diskR.aggregate_latest)} / ${fmtBytesPerSec(diskW.aggregate_latest)}`, `Bytes per second`, statusBadge(diskR.available ? "HEALTHY" : "UNAVAILABLE"))}
    </div>

    <div class="grid-2">
      <div class="card">
        <div class="card-header">
          <span class="card-title">CPU Utilization (%) — Aggregate & Per-Pod</span>
          ${statusBadge(cpu.available ? "HEALTHY" : "UNAVAILABLE")}
        </div>
        ${renderLineChart({
          seriesList: buildMetricSeries(cpu, "CPU", "#38bdf8"),
          unit: "%",
          minY: 0,
          thresholds: [
            { value: 50, label: "Scale-Up / Target 50%", color: "#f59e0b" },
            { value: 35, label: "Scale-Down 35%", color: "#818cf8" },
          ],
        })}
      </div>

      <div class="card">
        <div class="card-header">
          <span class="card-title">Memory Utilization (%) — Aggregate & Per-Pod</span>
          ${statusBadge(mem.available ? "HEALTHY" : "UNAVAILABLE")}
        </div>
        ${renderLineChart({
          seriesList: buildMetricSeries(mem, "Mem", "#a78bfa"),
          unit: "%",
          minY: 0,
        })}
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <div class="card-header">
          <span class="card-title">Network Throughput (bytes/s)</span>
          ${statusBadge(netIn.available || netOut.available ? "HEALTHY" : "UNAVAILABLE")}
        </div>
        ${renderLineChart({
          seriesList: [
            { label: "net_in_bps (agg)", color: "#34d399", points: netIn.aggregate_series || [] },
            { label: "net_out_bps (agg)", color: "#38bdf8", dashed: true, points: netOut.aggregate_series || [] },
          ],
          unit: "",
          minY: 0,
        })}
      </div>

      <div class="card">
        <div class="card-header">
          <span class="card-title">Disk I/O Throughput (bytes/s)</span>
          ${statusBadge(diskR.available || diskW.available ? "HEALTHY" : "UNAVAILABLE")}
        </div>
        ${renderLineChart({
          seriesList: [
            { label: "disk_read_bytes_per_sec (agg)", color: "#fbbf24", points: diskR.aggregate_series || [] },
            { label: "disk_write_bytes_per_sec (agg)", color: "#fb7185", dashed: true, points: diskW.aggregate_series || [] },
          ],
          unit: "",
          minY: 0,
        })}
      </div>
    </div>

    <div class="card">
      <div class="card-header"><span class="card-title">Per-Pod Exporter Snapshot (Active Pods)</span></div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr><th>Pod</th><th>CPU</th><th>Memory</th><th>Net In</th><th>Net Out</th><th>Disk R / W</th></tr>
          </thead>
          <tbody>
            ${perPodTable.length ? perPodTable.join("") : `<tr><td colspan="6" class="muted">No active exporter pod samples available.</td></tr>`}
          </tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <div class="card-header"><span class="card-title">Prometheus Active Scrape Targets</span></div>
      <div class="table-wrap">
        <table>
          <thead><tr><th>Job</th><th>Pod / Target</th><th>Health</th><th>Last Scrape</th><th>Error</th></tr></thead>
          <tbody>${targetRows}</tbody>
        </table>
      </div>
    </div>
  `;

  root.querySelectorAll(".range-btn").forEach((btn) => {
    btn.onclick = async () => {
      setRange(btn.dataset.range);
      await refreshNow();
    };
  });
}
