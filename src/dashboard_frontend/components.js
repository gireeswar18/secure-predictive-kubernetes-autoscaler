import { escapeHtml } from "./api.js";

export function badgeClassFor(status) {
  const s = String(status || "").toUpperCase();
  if (s === "NOT EVALUATED" || s === "NOT_EVALUATED" || s === "UNKNOWN") {
    return "badge-unknown";
  }
  if (
    ["HEALTHY", "READY", "PASS", "ALLOW", "OPA_ALLOW", "BENIGN", "ACTIVE", "PRIMARY_ACTIVE", "STAND_BY_PROMOTED", "STANDBY_PROMOTED", "SUCCEEDED", "ALLOW_BENIGN", "ACTUAL", "EXECUTED"].some(
      (k) => s.includes(k)
    )
  ) {
    return "badge-ok";
  }
  if (["DRY_RUN", "INFO", "HOLD", "WAITING", "INACTIVE", "WARM", "PROPOSED", "HISTORICAL", "NOOP"].some((k) => s.includes(k))) {
    return "badge-info";
  }
  if (["DEGRADED", "WARN", "STALE", "INCOMPLETE", "SCALE_", "NOT EXECUTED", "NO_ACTUATION"].some((k) => s.includes(k))) {
    return "badge-warn";
  }
  if (["UNAVAILABLE", "ERROR", "FAIL", "DENY", "ATTACK", "BLOCK"].some((k) => s.includes(k))) {
    return "badge-err";
  }
  return "badge-unknown";
}

export function normalizeOpaStatus(opa, fallbackReason = null) {
  const raw = typeof opa === "string" ? opa : opa?.status || opa?.decision || "";
  const upper = String(raw || "").trim().toUpperCase();
  if (upper === "ALLOW" || upper === "OPA_ALLOW") {
    return {
      state: "ALLOW",
      explanation: opa?.reason || fallbackReason || "Policy validation passed.",
    };
  }
  if (upper === "DENY" || upper === "OPA_DENY") {
    const violations = Array.isArray(opa?.violations) && opa.violations.length
      ? opa.violations.join("; ")
      : null;
    return {
      state: "DENY",
      explanation: violations || opa?.reason || fallbackReason || "Policy validation rejected the decision.",
    };
  }
  return {
    state: "NOT EVALUATED",
    explanation: fallbackReason || "No eligible prediction has been evaluated by OPA yet.",
  };
}

export function summarizeApplicationPods(podsData) {
  const exp = podsData?.lstm_experiments || {};
  const available = Boolean(exp.available);
  if (!available) {
    return {
      available: false,
      error: exp.error || podsData?._error || "Unable to retrieve Kubernetes pod state.",
      activePrimary: null,
      promotedStandby: null,
      inactiveWarmStandby: null,
      activeTotal: null,
      totalStandby: null,
      pods: [],
    };
  }
  const pods = exp.pods || [];
  const primaryPods = pods.filter((p) => p.role === "primary_active");
  const promotedPods = pods.filter((p) => p.role === "standby_promoted");
  const warmStandbyPods = pods.filter((p) => p.role === "standby_warm_inactive");
  const activePrimary = primaryPods.length;
  const promotedStandby = promotedPods.length;
  const inactiveWarmStandby = warmStandbyPods.length;
  return {
    available: true,
    error: null,
    activePrimary,
    promotedStandby,
    inactiveWarmStandby,
    activeTotal: activePrimary + promotedStandby,
    totalStandby: promotedStandby + inactiveWarmStandby,
    pods: [...primaryPods, ...promotedPods, ...warmStandbyPods],
  };
}

export function statusBadge(label, explicitClass = null) {
  const text = label || "UNKNOWN";
  const cls = explicitClass || badgeClassFor(text);
  return `<span class="badge ${cls}">${escapeHtml(text)}</span>`;
}

export function kpiCard(title, value, sub = "", badgeHtml = "") {
  return `
    <div class="card">
      <div class="card-header">
        <span class="card-title">${escapeHtml(title)}</span>
        ${badgeHtml}
      </div>
      <div class="kpi-value mono">${escapeHtml(value)}</div>
      <div class="kpi-sub">${escapeHtml(sub)}</div>
    </div>
  `;
}

export function noticeBox(message, kind = "info") {
  return `<div class="notice notice-${kind}">${escapeHtml(message)}</div>`;
}

export function loadingCard(title, message = "Loading live data...") {
  return `
    <div class="card">
      <div class="card-header">
        <span class="card-title">${escapeHtml(title)}</span>
        ${statusBadge("LOADING", "badge-unknown")}
      </div>
      <div class="small muted">${escapeHtml(message)}</div>
    </div>
  `;
}

export function errorCard(title, err, retryAttr = "") {
  const msg = typeof err === "string" ? err : err?.message || "Unknown error";
  const kind = err?.kind ? ` [${err.kind.toUpperCase()}]` : "";
  return `
    <div class="card">
      <div class="card-header">
        <span class="card-title">${escapeHtml(title)}</span>
        ${statusBadge("UNAVAILABLE")}
      </div>
      <div class="notice notice-err" style="margin-bottom:8px;">
        ${escapeHtml(`${msg}${kind}`)}
      </div>
      ${retryAttr ? `<button class="btn btn-secondary small" ${retryAttr}>Retry</button>` : ""}
    </div>
  `;
}

export function showToast(message, isError = false) {
  const box = document.getElementById("toast-container");
  if (!box) return;
  const el = document.createElement("div");
  el.className = `toast ${isError ? "toast-err" : "toast-ok"}`;
  el.textContent = message;
  box.appendChild(el);
  setTimeout(() => el.remove(), 5000);
}

export function confirmDialog({ title, body, extraHtml = "", danger = false }) {
  return new Promise((resolve) => {
    const backdrop = document.getElementById("confirm-modal");
    const titleEl = document.getElementById("modal-title");
    const bodyEl = document.getElementById("modal-body");
    const extraEl = document.getElementById("modal-extra");
    const okBtn = document.getElementById("modal-confirm-btn");
    const cancelBtn = document.getElementById("modal-cancel-btn");

    titleEl.textContent = title;
    bodyEl.textContent = body;
    extraEl.innerHTML = extraHtml;
    okBtn.className = `btn ${danger ? "btn-danger" : "btn-primary"}`;
    backdrop.classList.remove("hidden");

    const cleanup = (result) => {
      backdrop.classList.add("hidden");
      okBtn.onclick = null;
      cancelBtn.onclick = null;
      resolve(result);
    };

    cancelBtn.onclick = () => cleanup({ confirmed: false });
    okBtn.onclick = () => {
      const inputs = {};
      extraEl.querySelectorAll("input, select").forEach((el) => {
        if (el.id) inputs[el.id] = el.value;
      });
      cleanup({ confirmed: true, inputs });
    };
  });
}
