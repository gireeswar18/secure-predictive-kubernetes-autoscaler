import { escapeHtml, fmtIstTime } from "./api.js";

/**
 * Render an inline responsive SVG line chart with optional threshold lines.
 * Expects actual backend points `[{ t: epochSec, iso: string, v: number | null }]`.
 */
export function renderLineChart({
  seriesList = [],
  unit = "",
  thresholds = [],
  emptyMessage = "No telemetry samples available for this range.",
  minY = null,
  maxY = null,
}) {
  const validValues = [];
  const allTimes = [];
  for (const s of seriesList) {
    for (const p of s.points || []) {
      if (p.v !== null && p.v !== undefined && Number.isFinite(Number(p.v))) {
        validValues.push(Number(p.v));
      }
      if (p.t !== null && p.t !== undefined) {
        allTimes.push(Number(p.t));
      }
    }
  }
  for (const th of thresholds) {
    validValues.push(Number(th.value));
  }

  if (validValues.length === 0 || allTimes.length === 0) {
    return `<div class="notice notice-warn">${escapeHtml(emptyMessage)}</div>`;
  }

  const w = 720;
  const h = 210;
  const padL = 52;
  const padR = 16;
  const padT = 14;
  const padB = 28;
  const pw = w - padL - padR;
  const ph = h - padT - padB;

  const tMin = Math.min(...allTimes);
  const tMax = Math.max(...allTimes) === tMin ? tMin + 60 : Math.max(...allTimes);
  let yLow = minY !== null ? minY : Math.min(...validValues);
  let yHigh = maxY !== null ? maxY : Math.max(...validValues);
  if (yHigh === yLow) {
    yHigh = yLow + 10;
    yLow = Math.max(0, yLow - 5);
  } else {
    const pad = (yHigh - yLow) * 0.1;
    if (minY === null) yLow = Math.max(0, yLow - pad);
    if (maxY === null) yHigh = yHigh + pad;
  }

  const xOf = (t) => padL + ((t - tMin) / (tMax - tMin)) * pw;
  const yOf = (v) => padT + ph - ((v - yLow) / (yHigh - yLow)) * ph;

  // Grid & Y labels
  const gridLines = [];
  for (let i = 0; i <= 4; i++) {
    const frac = i / 4;
    const val = yLow + (1 - frac) * (yHigh - yLow);
    const yy = padT + frac * ph;
    gridLines.push(
      `<line x1="${padL}" y1="${yy.toFixed(1)}" x2="${w - padR}" y2="${yy.toFixed(1)}" stroke="#1e293b" stroke-width="1" />`,
      `<text x="${padL - 6}" y="${(yy + 4).toFixed(1)}" text-anchor="end" fill="#94a3b8" font-size="10">${val.toFixed(1)}${escapeHtml(unit)}</text>`
    );
  }

  // Threshold reference dashed lines
  const threshSvg = thresholds.map((th) => {
    const yy = yOf(Number(th.value));
    if (yy < padT || yy > h - padB) return "";
    return `
      <line x1="${padL}" y1="${yy.toFixed(1)}" x2="${w - padR}" y2="${yy.toFixed(1)}"
            stroke="${th.color || "#f59e0b"}" stroke-width="1.2" stroke-dasharray="5,4" />
      <text x="${w - padR - 4}" y="${(yy - 4).toFixed(1)}" text-anchor="end"
            fill="${th.color || "#fbbf24"}" font-size="10">${escapeHtml(th.label)}</text>
    `;
  });

  // Data paths (break path on nulls so missing points are not bridged)
  const pathsSvg = [];
  const dotsSvg = [];
  for (const s of seriesList) {
    const color = s.color || "#38bdf8";
    let d = "";
    let penDown = false;
    for (const p of s.points || []) {
      if (p.v === null || p.v === undefined || !Number.isFinite(Number(p.v))) {
        penDown = false;
        continue;
      }
      const x = xOf(Number(p.t)).toFixed(1);
      const y = yOf(Number(p.v)).toFixed(1);
      d += penDown ? ` L ${x} ${y}` : ` M ${x} ${y}`;
      penDown = true;
      if (s.showDots) {
        dotsSvg.push(`<circle cx="${x}" cy="${y}" r="3.2" fill="${color}" />`);
      }
    }
    if (d) {
      pathsSvg.push(
        `<path d="${d}" fill="none" stroke="${color}" stroke-width="2" ${s.dashed ? 'stroke-dasharray="4,3"' : ""} />`
      );
    }
  }

  // Time labels (start, mid, end) in IST
  const fmtT = (epochSec) => `${fmtIstTime(new Date(epochSec * 1000).toISOString())} IST`;
  const xLabels = [
    `<text x="${padL}" y="${h - 8}" text-anchor="start" fill="#94a3b8" font-size="10">${fmtT(tMin)}</text>`,
    `<text x="${(padL + pw / 2).toFixed(1)}" y="${h - 8}" text-anchor="middle" fill="#94a3b8" font-size="10">${fmtT((tMin + tMax) / 2)}</text>`,
    `<text x="${w - padR}" y="${h - 8}" text-anchor="end" fill="#94a3b8" font-size="10">${fmtT(tMax)}</text>`,
  ];

  const legend = seriesList
    .map(
      (s) =>
        `<span><span class="legend-dot" style="background:${s.color || "#38bdf8"}"></span>${escapeHtml(s.label)}</span>`
    )
    .join("");

  return `
    <div class="chart-box">
      <svg class="chart-svg" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">
        ${gridLines.join("")}
        ${threshSvg.join("")}
        ${pathsSvg.join("")}
        ${dotsSvg.join("")}
        ${xLabels.join("")}
      </svg>
      <div class="chart-legend">${legend}</div>
    </div>
  `;
}
