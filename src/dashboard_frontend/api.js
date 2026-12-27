/** Centralized API client and formatting utilities (strictly no fabricated fallbacks). */

export function escapeHtml(val) {
  const s = val === null || val === undefined ? "" : String(val);
  return s
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

export function fmtNum(val, decimals = 2, suffix = "") {
  if (val === null || val === undefined || Number.isNaN(Number(val))) {
    return "Unavailable";
  }
  return `${Number(val).toFixed(decimals)}${suffix}`;
}

export function fmtBytesPerSec(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) {
    return "Unavailable";
  }
  const n = Number(val);
  if (n >= 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(2)} MiB/s`;
  if (n >= 1024) return `${(n / 1024).toFixed(2)} KiB/s`;
  return `${n.toFixed(1)} B/s`;
}

const IST_DT_FMT = new Intl.DateTimeFormat("en-GB", {
  timeZone: "Asia/Kolkata",
  day: "2-digit",
  month: "short",
  year: "numeric",
  hour: "numeric",
  minute: "2-digit",
  hour12: true,
});

const IST_TIME_FMT = new Intl.DateTimeFormat("en-GB", {
  timeZone: "Asia/Kolkata",
  hour: "numeric",
  minute: "2-digit",
  hour12: true,
});

export function fmtIst(isoStr) {
  if (!isoStr) return "Unavailable";
  const dt = new Date(isoStr);
  if (Number.isNaN(dt.getTime())) return String(isoStr);
  return `${IST_DT_FMT.format(dt).replace(/\bam\b/g, "AM").replace(/\bpm\b/g, "PM")} IST`;
}

export function fmtIstTime(isoStr) {
  if (!isoStr) return "Unavailable";
  const dt = new Date(isoStr);
  if (Number.isNaN(dt.getTime())) return String(isoStr);
  return `${IST_TIME_FMT.format(dt).replace(/\bam\b/g, "AM").replace(/\bpm\b/g, "PM")}`;
}

export function fmtUtc(isoStr) {
  return fmtIst(isoStr);
}

function makeTypedError(message, kind, extras = {}) {
  const err = new Error(message);
  err.kind = kind;
  Object.assign(err, extras);
  return err;
}

async function requestJson(path, options = {}) {
  const timeoutMs = Number(options.timeoutMs || 20000);
  const controller = new AbortController();
  let timedOut = false;

  const externalSignal = options.signal;
  if (externalSignal?.aborted) {
    throw makeTypedError(
      externalSignal.reason?.message || "Request cancelled",
      "aborted",
      { isCancellation: true }
    );
  }

  const onExternalAbort = () => {
    controller.abort(externalSignal.reason || new DOMException("Request cancelled", "AbortError"));
  };
  if (externalSignal) {
    externalSignal.addEventListener("abort", onExternalAbort, { once: true });
  }

  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort(new DOMException(`Request timed out after ${Math.round(timeoutMs / 1000)}s`, "TimeoutError"));
  }, timeoutMs);

  let resp;
  try {
    resp = await fetch(path, {
      method: options.method || "GET",
      cache: "no-store",
      headers: {
        ...(options.body ? { "Content-Type": "application/json" } : {}),
        ...(options.headers || {}),
      },
      body: options.body ? JSON.stringify(options.body) : undefined,
      signal: controller.signal,
    });
  } catch (err) {
    if (timedOut) {
      throw makeTypedError(`Request timed out after ${Math.round(timeoutMs / 1000)}s (${path})`, "timeout");
    }
    if (err?.name === "AbortError" || externalSignal?.aborted) {
      throw makeTypedError(
        err?.message && !err.message.includes("without reason") ? err.message : "Request cancelled",
        "aborted",
        { isCancellation: true }
      );
    }
    throw makeTypedError(`Backend unreachable (${err?.message || "network error"})`, "network");
  } finally {
    clearTimeout(timer);
    if (externalSignal) {
      externalSignal.removeEventListener("abort", onExternalAbort);
    }
  }

  const text = await resp.text();
  let data = null;
  if (text.trim()) {
    try {
      data = JSON.parse(text);
    } catch {
      throw makeTypedError(
        `Malformed JSON response from backend (HTTP ${resp.status} on ${path})`,
        "malformed",
        { status: resp.status, raw: text.slice(0, 200) }
      );
    }
  } else {
    data = {};
  }

  if (!resp.ok) {
    const msg = data?.error || data?.detail?.error || data?.detail || `HTTP ${resp.status}`;
    throw makeTypedError(typeof msg === "string" ? msg : JSON.stringify(msg), "http", {
      status: resp.status,
      payload: data,
    });
  }
  return data;
}

export const api = {
  getHealth: (opts) => requestJson("/api/dashboard/health", opts),
  getOverview: (opts) => requestJson("/api/dashboard/overview", opts),
  getSecurity: (opts) => requestJson("/api/dashboard/security", opts),
  getMonitoring: (rangeKey = "3h", opts) =>
    requestJson(`/api/dashboard/monitoring?range=${encodeURIComponent(rangeKey)}`, opts),
  getPredictions: (opts) => requestJson("/api/dashboard/predictions", opts),
  getAutoscaling: (opts) => requestJson("/api/dashboard/autoscaling", opts),
  getPods: (opts) => requestJson("/api/dashboard/pods", opts),
  getOpa: (opts) => requestJson("/api/dashboard/opa", opts),
  getEvents: ({ component = "", event_type = "", severity = "", limit = 150 } = {}, opts) => {
    const qs = new URLSearchParams();
    if (component) qs.set("component", component);
    if (event_type) qs.set("event_type", event_type);
    if (severity) qs.set("severity", severity);
    if (limit) qs.set("limit", String(limit));
    return requestJson(`/api/dashboard/events?${qs.toString()}`, opts);
  },
  getControls: (opts) => requestJson("/api/dashboard/controls", opts),
  triggerAutoscalerCycle: () => requestJson("/api/dashboard/actions/autoscaler/cycle", { method: "POST", body: {} }),
  switchAutoscalerMode: (dryRun, bearerToken) =>
    requestJson("/api/dashboard/actions/autoscaler/mode", {
      method: "POST",
      body: { dry_run: dryRun },
      headers: { Authorization: `Bearer ${bearerToken}` },
    }),
  triggerPredictionRun: (force = false) =>
    requestJson(`/api/dashboard/actions/prediction/run?force=${force ? "true" : "false"}`, {
      method: "POST",
      body: {},
    }),
  startTraffic: (payload) =>
    requestJson("/api/dashboard/actions/traffic/start", { method: "POST", body: payload }),
  stopTraffic: () => requestJson("/api/dashboard/actions/traffic/stop", { method: "POST", body: {} }),
  unblockMitigation: (srcIp = null) =>
    requestJson("/api/dashboard/actions/mitigation/unblock", { method: "POST", body: { src_ip: srcIp } }),
};
