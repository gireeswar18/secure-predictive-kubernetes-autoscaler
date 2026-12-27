import { api, escapeHtml, fmtUtc } from "./api.js";
import { badgeClassFor, errorCard } from "./components.js";
import { renderOverview } from "./pages/overview.js";
import { renderSecurity } from "./pages/security.js";
import { renderMonitoring } from "./pages/monitoring.js";
import { renderPredictions } from "./pages/predictions.js";
import { renderAutoscaling } from "./pages/autoscaling.js";
import { renderControls } from "./pages/controls.js";
import { renderTrafficCpu } from "./pages/traffic_cpu.js";

async function fetchTrafficAndCpu(opts) {
  const [secRes, monRes] = await Promise.allSettled([
    api.getSecurity(opts),
    api.getMonitoring("30m", opts),
  ]);
  if (secRes.status === "rejected" && monRes.status === "rejected") {
    throw secRes.reason;
  }
  const security = secRes.status === "fulfilled"
    ? secRes.value
    : { traffic_generator: { _ok: false, _error: secRes.reason?.message || "Unavailable" }, gateway_stats: { _ok: false } };
  const monitoring = monRes.status === "fulfilled"
    ? monRes.value
    : { prometheus_available: false, prometheus_error: monRes.reason?.message || "Unavailable", metrics: {} };
  return {
    security,
    monitoring,
    generated_at_iso: security.generated_at_iso || monitoring.generated_at_iso,
  };
}

async function fetchAutoscalingAndPods(opts) {
  const [autoRes, podsRes] = await Promise.allSettled([
    api.getAutoscaling(opts),
    api.getPods(opts),
  ]);
  if (autoRes.status === "rejected" && podsRes.status === "rejected") {
    throw autoRes.reason;
  }
  const autoData = autoRes.status === "fulfilled" ? autoRes.value : { _error: autoRes.reason?.message || "Autoscaler unavailable" };
  const podsData = podsRes.status === "fulfilled" ? podsRes.value : { _error: podsRes.reason?.message || "Pods unavailable" };
  return {
    ...autoData,
    podsData,
    generated_at_iso: autoData.generated_at_iso || podsData.generated_at_iso,
  };
}

async function fetchControlsAndEvents(st, opts) {
  const [ctrlRes, evRes] = await Promise.allSettled([
    api.getControls(opts),
    api.getEvents(st.eventFilters, opts),
  ]);
  if (ctrlRes.status === "rejected" && evRes.status === "rejected") {
    throw ctrlRes.reason;
  }
  const ctrlData = ctrlRes.status === "fulfilled" ? ctrlRes.value : { _error: ctrlRes.reason?.message || "Controls unavailable" };
  const evData = evRes.status === "fulfilled" ? evRes.value : { _error: evRes.reason?.message || "Events unavailable", events: [], logs: {} };
  return {
    ...ctrlData,
    eventsData: evData,
    generated_at_iso: ctrlData.generated_at_iso || evData.generated_at_iso,
  };
}

const PAGES = {
  overview: { title: "Overview", selfManaged: true, render: renderOverview },
  security: { title: "Traffic Security", fetch: (st, opts) => api.getSecurity(opts), render: renderSecurity },
  monitoring: {
    title: "Resource Monitoring",
    fetch: (st, opts) => api.getMonitoring(st.monitoringRange, opts),
    render: renderMonitoring,
  },
  predictions: { title: "Predictions", fetch: (st, opts) => api.getPredictions(opts), render: renderPredictions },
  autoscaling: {
    title: "Autoscaling & Pods",
    fetch: (_st, opts) => fetchAutoscalingAndPods(opts),
    render: renderAutoscaling,
  },
  controls: {
    title: "System Controls & Events",
    fetch: (st, opts) => fetchControlsAndEvents(st, opts),
    render: renderControls,
  },
  traffic_cpu: {
    title: "Traffic & CPU Monitor",
    fetch: (_st, opts) => fetchTrafficAndCpu(opts),
    render: renderTrafficCpu,
  },
};

const state = {
  activePage: "overview",
  monitoringRange: "3h",
  eventFilters: { component: "", severity: "", event_type: "" },
  pollMs: 15000,
  timerId: null,
  inFlight: false,
  navSeq: 0,
  activeAbortController: null,
};

function updateTopbarHealth(statusText, generatedAtIso, errorText = null) {
  const pill = document.getElementById("global-status-pill");
  const refEl = document.getElementById("last-refresh-label");
  if (pill) {
    const label = statusText || "UNKNOWN";
    pill.textContent = label;
    pill.className = `badge ${badgeClassFor(label)}`;
    pill.title = errorText || label;
  }
  if (refEl) {
    refEl.textContent = generatedAtIso
      ? `Updated ${fmtUtc(generatedAtIso)}`
      : errorText
      ? `Health check: ${errorText}`
      : "Refresh pending";
  }
}

function clearPollTimer() {
  if (state.timerId !== null) {
    clearTimeout(state.timerId);
    state.timerId = null;
  }
}

function scheduleNextPoll() {
  clearPollTimer();
  const effectivePollMs =
    state.activePage === "traffic_cpu"
      ? (state.pollMs > 0 ? Math.min(state.pollMs, 5000) : 5000)
      : state.pollMs;
  if (effectivePollMs > 0) {
    state.timerId = setTimeout(() => refreshCurrentPage({ trigger: "poll" }), effectivePollMs);
  }
}

async function refreshHealthBanner(signal) {
  try {
    const health = await api.getHealth({ signal });
    if (signal?.aborted) return;
    updateTopbarHealth(health.overall_status, health.checked_at_iso);
  } catch (err) {
    if (err?.isCancellation || signal?.aborted) return;
    updateTopbarHealth("UNAVAILABLE", null, err.message);
  }
}

async function refreshCurrentPage({ trigger = "manual" } = {}) {
  if (state.inFlight && trigger === "poll") {
    return;
  }
  if (state.activeAbortController && trigger !== "poll") {
    state.activeAbortController.abort(new DOMException("Superseded by newer view or refresh", "AbortError"));
  }
  clearPollTimer();

  const mySeq = ++state.navSeq;
  const controller = new AbortController();
  state.activeAbortController = controller;
  state.inFlight = true;

  const pageKey = state.activePage;
  const pageDef = PAGES[pageKey] || PAGES.overview;
  const root = document.getElementById("page-content");
  const titleEl = document.getElementById("page-title");
  const refreshBtn = document.getElementById("refresh-now-btn");
  const refLabel = document.getElementById("last-refresh-label");
  if (titleEl) titleEl.textContent = pageDef.title;
  if (refreshBtn && trigger !== "poll") {
    refreshBtn.textContent = "Refreshing...";
  }
  if (refLabel && trigger !== "poll") {
    refLabel.textContent = "Refreshing...";
  }

  const isStaleNav = () => mySeq !== state.navSeq || controller.signal.aborted;

  // Refresh global health indicator independently so its failure never blocks the page
  refreshHealthBanner(controller.signal);

  try {
    if (pageDef.selfManaged) {
      await pageDef.render(root, null, {
        state,
        signal: controller.signal,
        isStale: isStaleNav,
        setRange: (r) => {
          state.monitoringRange = r;
        },
        setEventFilters: (f) => {
          state.eventFilters = { ...f };
        },
        refreshNow: () => refreshCurrentPage({ trigger: "manual" }),
      });
    } else {
      const pageData = await pageDef.fetch(state, { signal: controller.signal });
      if (isStaleNav()) return;
      await pageDef.render(root, pageData, {
        state,
        signal: controller.signal,
        isStale: isStaleNav,
        setRange: (r) => {
          state.monitoringRange = r;
        },
        setEventFilters: (f) => {
          state.eventFilters = { ...f };
        },
        refreshNow: () => refreshCurrentPage({ trigger: "manual" }),
      });
      if (pageData?.generated_at_iso && refLabel) {
        refLabel.textContent = `Updated ${fmtUtc(pageData.generated_at_iso)}`;
      }
    }
  } catch (err) {
    if (err?.isCancellation || isStaleNav()) return;
    if (root) {
      root.innerHTML = errorCard(`Failed to load ${pageDef.title}`, err, `id="page-retry-btn"`);
      const retryBtn = document.getElementById("page-retry-btn");
      if (retryBtn) retryBtn.onclick = () => refreshCurrentPage({ trigger: "manual" });
    }
  } finally {
    if (state.activeAbortController === controller) {
      state.activeAbortController = null;
      state.inFlight = false;
      if (refreshBtn) refreshBtn.textContent = "Refresh Now";
    }
    scheduleNextPoll();
  }
}

function switchPage(pageKey) {
  if (!PAGES[pageKey]) return;
  state.activePage = pageKey;
  document.querySelectorAll("#sidebar-nav .nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.page === pageKey);
  });
  const root = document.getElementById("page-content");
  if (root) root.innerHTML = `<div class="loading-box">Loading ${escapeHtml(PAGES[pageKey].title)}...</div>`;
  refreshCurrentPage({ trigger: "navigate" });
}

function init() {
  document.querySelectorAll("#sidebar-nav .nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchPage(btn.dataset.page));
  });

  const refreshBtn = document.getElementById("refresh-now-btn");
  if (refreshBtn) refreshBtn.addEventListener("click", () => refreshCurrentPage({ trigger: "manual" }));

  const pollSel = document.getElementById("poll-interval-select");
  if (pollSel) {
    state.pollMs = Number(pollSel.value || 15000);
    pollSel.addEventListener("change", () => {
      state.pollMs = Number(pollSel.value || 0);
      scheduleNextPoll();
    });
  }

  refreshCurrentPage({ trigger: "init" });
}

if (document.readyState === "loading") {
  window.addEventListener("DOMContentLoaded", init);
} else {
  init();
}
