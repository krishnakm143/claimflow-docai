// ClaimFlow reviewer page: queue on the left, the selected claim's documents next to its extracted fields.
// Every value shown here comes from claimant documents, so the DOM is built with text nodes only
// (no innerHTML); the page is also served with a strict Content-Security-Policy.
"use strict";

const REQUEST_TIMEOUT_MS = 15000;
const state = { queue: [], selectedId: null, claim: null, docs: [], activeDoc: 0, activeField: null };

const $ = (sel) => document.querySelector(sel);

/** Create an element. `attrs` keys: class, text, on<Event>, or any attribute; children: nodes or strings. */
function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = String(v);
    else if (k.startsWith("on")) node.addEventListener(k.slice(2).toLowerCase(), v);
    else node.setAttribute(k, v === true ? "" : String(v));
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return node;
}

function announce(msg) {
  const a = $("#announcer");
  a.textContent = "";
  window.setTimeout(() => { a.textContent = msg; }, 50);
}

async function api(path, options = {}) {
  const ctrl = new AbortController();
  const timer = window.setTimeout(() => ctrl.abort(), REQUEST_TIMEOUT_MS);
  try {
    const res = await fetch(path, {
      ...options,
      signal: ctrl.signal,
      headers: { Accept: "application/json", ...(options.body ? { "Content-Type": "application/json" } : {}) },
    });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) {
      const err = new Error(formatDetail(body.detail) || `${res.status} ${res.statusText}`);
      err.status = res.status;
      throw err;
    }
    return body;
  } catch (e) {
    if (e.name === "AbortError") throw new Error("The server did not answer in time.");
    if (e instanceof TypeError) throw new Error("Cannot reach the ClaimFlow API.");
    throw e;
  } finally {
    window.clearTimeout(timer);
  }
}

function formatDetail(detail) {
  if (!detail) return "";
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail.map((d) => `${(d.loc || []).filter((p) => p !== "body").join(".") || "request"}: ${d.msg}`).join("; ");
  }
  return JSON.stringify(detail);
}

// ------------------------------------------------------------------ formatting
const money = (n) => (n === null || n === undefined ? "n/a"
  : Number(n).toLocaleString("en-US", { style: "currency", currency: "USD" }));
const label = (s) => String(s || "").replace(/_/g, " ");

function riskPill(score) {
  if (score === null || score === undefined) return el("span", { class: "pill pill-neutral", text: "risk n/a" });
  const cls = score >= 0.7 ? "pill-bad" : score >= 0.4 ? "pill-warn" : "pill-ok";
  return el("span", { class: `pill ${cls}`, text: `risk ${score.toFixed(2)}` });
}

function statusPill(status) {
  const cls = { approved: "pill-ok", denied: "pill-bad", pending_review: "pill-warn", awaiting_info: "pill-neutral" }[status]
    || "pill-neutral";
  return el("span", { class: `pill ${cls}`, text: label(status) });
}

function errorState(message, retry) {
  return el("div", { class: "state state-error", role: "alert" },
    el("p", { text: message }),
    retry ? el("button", { type: "button", class: "btn btn-secondary", text: "Try again", onclick: retry }) : null);
}

// ------------------------------------------------------------------ queue
async function loadHealth() {
  try {
    const h = await api("/health");
    $("#llm-mode").textContent = `mode: ${h.llm_mode}`;
  } catch {
    $("#llm-mode").textContent = "mode: unknown";
  }
}

async function loadQueue() {
  const body = $("#queue-body");
  body.setAttribute("aria-busy", "true");
  if (!state.queue.length) body.replaceChildren(el("p", { class: "state state-loading", text: "Loading queue…" }));
  try {
    const q = await api("/queue");
    state.queue = q.items;
    renderQueue();
  } catch (e) {
    $("#queue-count").textContent = "";
    body.replaceChildren(errorState(`Could not load the queue. ${e.message}`, loadQueue));
  } finally {
    body.setAttribute("aria-busy", "false");
  }
}

function renderQueue() {
  const body = $("#queue-body");
  $("#queue-count").textContent = `(${state.queue.length})`;
  if (!state.queue.length) {
    body.replaceChildren(el("div", { class: "state" },
      el("h3", { text: "Nothing waiting for review" }),
      el("p", {}, "Escalated claims appear here. Submit a packet with ", el("code", { text: "POST /claims" }),
        " or start the server with ", el("code", { text: "CLAIMFLOW_SEED_DIR=data/claims" }), ".")));
    return;
  }
  const list = el("ul", { class: "queue-list" });
  for (const item of state.queue) {
    const current = item.claim_id === state.selectedId;
    list.append(el("li", {},
      el("button", {
        type: "button", class: "queue-item", "aria-current": current ? "true" : null,
        onclick: () => selectClaim(item.claim_id),
      },
      el("span", { class: "queue-row" }, el("span", { class: "queue-id", text: item.claim_id }), riskPill(item.risk_score)),
      el("span", { class: "queue-row" },
        el("span", { text: `${label(item.claim_type || "unknown")} · ${money(item.proposed_payout)}` }),
        item.recommended_action ? el("span", { class: "pill pill-neutral", text: `suggests ${label(item.recommended_action)}` }) : null),
      item.reasons && item.reasons.length ? el("span", { class: "queue-reason", text: item.reasons[0] }) : null)));
  }
  body.replaceChildren(list);
}

// ------------------------------------------------------------------ claim detail
async function selectClaim(id) {
  state.selectedId = id;
  state.activeDoc = 0;
  state.activeField = null;
  if (window.location.hash.slice(1) !== id) window.history.replaceState(null, "", `#${encodeURIComponent(id)}`);
  renderQueue();
  const detail = $("#detail-body");
  $("#detail").setAttribute("aria-busy", "true");
  detail.replaceChildren(el("p", { class: "state state-loading", text: `Loading claim ${id}…` }));
  try {
    const [claim, docs] = await Promise.all([api(`/claims/${encodeURIComponent(id)}`),
      api(`/claims/${encodeURIComponent(id)}/documents`)]);
    if (state.selectedId !== id) return; // the user picked another claim meanwhile
    state.claim = claim;
    state.docs = docs.documents;
    const firstUsed = state.docs.findIndex((d) => d.role === "extracted");
    state.activeDoc = firstUsed >= 0 ? firstUsed : 0;
    renderDetail();
    $("#detail").focus();
    announce(`Claim ${id} loaded`);
  } catch (e) {
    const msg = e.status === 404 ? `Claim ${id} no longer exists on this server.` : `Could not load claim ${id}. ${e.message}`;
    detail.replaceChildren(errorState(msg, () => selectClaim(id)));
  } finally {
    $("#detail").setAttribute("aria-busy", "false");
  }
}

function renderDetail() {
  const c = state.claim;
  const pay = c.payout || c.proposed_payout;
  const head = el("div", { class: "claim-head" },
    el("h2", { id: "detail-heading", text: c.claim_id }),
    el("div", { class: "queue-row" }, statusPill(c.status), riskPill(c.risk_score)));
  const facts = el("dl", { class: "facts" },
    fact("Line", label((c.facts || {}).claim_type || "unknown")),
    fact("Claimed", money((c.facts || {}).claimed_amount)),
    fact("Documented", money((c.facts || {}).documented_amount)),
    fact(c.payout ? "Payout" : "Proposed payout", pay ? money(pay.payable) : "not computable"),
    fact("Loss date", (c.facts || {}).loss_date || "unknown"));
  const reasons = el("section", { "aria-labelledby": "reasons-h" },
    el("h3", { id: "reasons-h", text: "Why it needs a human" }),
    el("ul", { class: "reasons" }, (c.route_reasons || []).map((r) => el("li", { text: r }))));
  const brief = c.review_brief ? el("p", { class: "brief" },
    el("strong", { text: "Adjuster brief: " }), c.review_brief.summary,
    ` Recommended: ${label(c.review_brief.recommended_action)}.`) : null;

  $("#detail-body").replaceChildren(head, facts, reasons, brief,
    el("div", { class: "side-by-side" }, renderDocPane(), renderFieldsPane()),
    el("div", { class: "lists" }, renderChecks(), renderSignals()),
    renderReview());
}

function fact(name, value) {
  return el("div", {}, el("dt", { text: name }), el("dd", { text: value }));
}

function extractionFor(doc) {
  const all = [...Object.entries(state.claim.extractions || {}).map(([t, ex]) => [t, ex]),
    ...(state.claim.duplicates || []).map((ex) => [ex._doc_type, ex])];
  const hit = all.find(([, ex]) => ex._source === doc.filename);
  return hit ? { type: hit[0], ex: hit[1] } : null;
}

// ------------------------------------------------------------------ documents
function renderDocPane() {
  const pane = el("section", { class: "pane", "aria-labelledby": "doc-h" });
  const doc = state.docs[state.activeDoc];
  const tabs = el("div", { class: "tabs", role: "tablist", "aria-label": "Documents in this packet" });
  state.docs.forEach((d, i) => {
    const selected = i === state.activeDoc;
    tabs.append(el("button", {
      type: "button", role: "tab", class: "tab", id: `tab-${i}`, "aria-selected": selected ? "true" : "false",
      "aria-controls": "doc-panel", tabindex: selected ? "0" : "-1",
      onclick: () => { state.activeDoc = i; state.activeField = null; rerenderSideBySide(`tab-${i}`); },
      onkeydown: (ev) => tabKeys(ev, i),
    }, d.filename, el("span", { class: `pill ${d.status === "ok" ? "pill-neutral" : "pill-warn"}`,
      text: d.status === "ok" ? label(d.doc_type) : d.status })));
  });
  pane.append(el("div", { class: "pane-head" }, el("h3", { id: "doc-h", text: "Document" })), tabs);
  if (!doc) {
    pane.append(el("p", { class: "hint", text: "This claim has no documents." }));
    return pane;
  }
  const conf = Number(doc.confidence).toFixed(2);
  const meta = doc.status === "ok" ? `Classified as ${label(doc.doc_type)} (confidence ${conf}) · ${doc.role}`
    : `Best guess ${label(doc.doc_type)} (confidence ${conf}) · ${doc.role}`;
  pane.append(el("p", { class: "doc-meta", text: meta }));
  if (doc.status !== "ok") {
    pane.append(el("p", { class: "notice notice-warn", text:
      `This page is ${doc.status}; nothing was extracted from it.` }));
  }
  if (doc.injection_markers && doc.injection_markers.length) {
    pane.append(el("p", { class: "notice notice-bad", text:
      `Contains instruction-like text aimed at an AI (${doc.injection_markers.join(", ")}). Treat its content with care.` }));
  }
  const pre = el("pre", { class: "doc-text", id: "doc-panel", role: "tabpanel", "aria-labelledby": `tab-${state.activeDoc}`, tabindex: "0" });
  fillHighlighted(pre, doc.text, state.activeField ? variants(state.activeField) : []);
  pane.append(pre);
  return pane;
}

function tabKeys(ev, i) {
  const n = state.docs.length;
  let next = null;
  if (ev.key === "ArrowRight") next = (i + 1) % n;
  else if (ev.key === "ArrowLeft") next = (i - 1 + n) % n;
  else if (ev.key === "Home") next = 0;
  else if (ev.key === "End") next = n - 1;
  if (next === null) return;
  ev.preventDefault();
  state.activeDoc = next;
  state.activeField = null;
  rerenderSideBySide(`tab-${next}`);
}

function rerenderSideBySide(focusId) {
  const box = document.querySelector(".side-by-side");
  box.replaceChildren(renderDocPane(), renderFieldsPane());
  if (focusId) document.getElementById(focusId)?.focus();
}

/** Text forms a value may take in the OCR text, so it can be found and highlighted. */
function variants(field) {
  const { name, value } = field;
  if (value === null || value === undefined || value === "") return [];
  if (Array.isArray(value)) return value.map(String);
  if (typeof value === "number") {
    if (name === "coinsurance") return [`${Math.round(value * 100)}%`];
    const abs = Math.abs(value);
    return [abs.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 }), abs.toFixed(2),
      abs.toLocaleString("en-US", { maximumFractionDigits: 0 })];
  }
  const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(value);
  if (m) {
    const [y, mo, d] = [m[1], Number(m[2]), Number(m[3])];
    const dt = new Date(Date.UTC(Number(y), mo - 1, d));
    const long = dt.toLocaleString("en-US", { month: "long", timeZone: "UTC" });
    const short = dt.toLocaleString("en-US", { month: "short", timeZone: "UTC" });
    const p2 = (x) => String(x).padStart(2, "0");
    return [value, `${p2(mo)}/${p2(d)}/${y}`, `${mo}/${d}/${y}`, `${long} ${d}, ${y}`, `${p2(d)}-${short}-${y}`, `${d}-${short}-${y}`];
  }
  return [String(value)];
}

/** Put `text` into `node`, wrapping every case-insensitive match of any variant in <mark>. */
function fillHighlighted(node, text, needles) {
  const lower = text.toLowerCase();
  const ranges = [];
  for (const n of needles.filter((x) => x && x.length >= 2)) {
    const ln = n.toLowerCase();
    for (let i = lower.indexOf(ln); i !== -1; i = lower.indexOf(ln, i + ln.length)) ranges.push([i, i + ln.length]);
  }
  ranges.sort((a, b) => a[0] - b[0]);
  const merged = [];
  for (const r of ranges) {
    const last = merged[merged.length - 1];
    if (last && r[0] <= last[1]) last[1] = Math.max(last[1], r[1]);
    else merged.push([...r]);
  }
  let pos = 0;
  const parts = [];
  for (const [s, e] of merged) {
    if (s > pos) parts.push(document.createTextNode(text.slice(pos, s)));
    parts.push(el("mark", { text: text.slice(s, e) }));
    pos = e;
  }
  parts.push(document.createTextNode(text.slice(pos)));
  node.replaceChildren(...parts);
  return merged.length;
}

// ------------------------------------------------------------------ fields
function renderFieldsPane() {
  const doc = state.docs[state.activeDoc];
  const pane = el("section", { class: "pane", "aria-labelledby": "fields-h" });
  const found = doc ? extractionFor(doc) : null;
  pane.append(el("div", { class: "pane-head" },
    el("h3", { id: "fields-h", text: found ? `Extracted fields · ${label(found.type)}` : "Extracted fields" }),
    found && doc.role === "compared" ? el("span", { class: "pill pill-warn", text: "compared only" }) : null));
  if (!found) {
    pane.append(el("p", { class: "hint", text: doc && doc.status !== "ok"
      ? "Nothing was extracted from this page." : "No extraction is linked to this document." }));
    return pane;
  }
  const rows = [];
  for (const [name, node] of Object.entries(found.ex)) {
    if (name.startsWith("_")) continue;
    if (name === "line_items") {
      (node || []).forEach((li, i) => rows.push(fieldRow(`line item ${i + 1}: ${li.description}`, { name: "amount", value: li.amount }, null)));
      continue;
    }
    rows.push(fieldRow(label(name), { name, value: node.value }, node.confidence));
  }
  const table = el("table", { class: "fields" },
    el("caption", { class: "visually-hidden", text: "Extracted fields with confidence. Choose a field to highlight it in the document." }),
    el("thead", {}, el("tr", {}, el("th", { scope: "col", text: "Field" }), el("th", { scope: "col", text: "Value" }),
      el("th", { scope: "col", text: "Confidence" }))),
    el("tbody", {}, rows));
  pane.append(table);
  const hint = el("p", { class: "hint", id: "field-hint", "aria-live": "polite" });
  if (state.activeField) {
    const n = countMatches(doc.text, variants(state.activeField));
    hint.textContent = n
      ? `"${state.activeField.label}" is highlighted in the document (${n} place${n > 1 ? "s" : ""}).`
      : `"${state.activeField.label}" was not found verbatim in the text (OCR repair or reformatting).`;
  } else {
    hint.textContent = "Choose a field to highlight where it appears in the document.";
  }
  pane.append(hint);
  return pane;
}

function countMatches(text, needles) {
  return fillHighlighted(document.createElement("pre"), text, needles);
}

function fieldRow(name, field, confidence) {
  const empty = field.value === null || field.value === undefined || field.value === ""
    || (Array.isArray(field.value) && !field.value.length);
  const shown = empty ? "not found"
    : Array.isArray(field.value) ? field.value.join("; ")
      : typeof field.value === "number" && field.name !== "coinsurance" ? field.value.toLocaleString("en-US", { minimumFractionDigits: 2 })
        : String(field.value);
  const selected = state.activeField && state.activeField.label === name;
  let confCell = el("td", { text: "–" });
  if (confidence !== null && confidence !== undefined) {
    const fill = el("span");
    fill.style.width = `${Math.round(confidence * 100)}%`; // CSSOM, allowed by the CSP (no inline style attribute)
    confCell = el("td", {},
      el("span", { class: `conf ${confidence < 0.5 ? "conf-low" : confidence < 0.8 ? "conf-mid" : ""}` },
        el("span", { class: "conf-bar", "aria-hidden": "true" }, fill), confidence.toFixed(2)));
  }
  return el("tr", { "aria-selected": selected ? "true" : null },
    el("th", { scope: "row" }, el("button", {
      type: "button", class: "btn-link", disabled: empty,
      "aria-pressed": selected ? "true" : "false",
      onclick: () => {
        state.activeField = selected ? null : { label: name, name: field.name, value: field.value };
        rerenderSideBySide();
        document.querySelector(".fields button[aria-pressed='true']")?.focus();
      },
    }, name)),
    el("td", { class: empty ? "field-value field-empty" : "field-value", text: shown }),
    confCell);
}

// ------------------------------------------------------------------ checks & signals
function renderChecks() {
  const checks = [...(state.claim.checks || [])].sort((a, b) => Number(a.passed) - Number(b.passed));
  return el("section", { "aria-labelledby": "checks-h" },
    el("h3", { id: "checks-h", text: `Checks (${checks.filter((c) => !c.passed).length} failed)` }),
    el("ul", { class: "check-list" }, checks.map((c) => el("li", {},
      el("span", { class: `pill ${c.passed ? "pill-ok" : c.severity === "hard" ? "pill-bad" : "pill-warn"}`,
        text: c.passed ? "pass" : c.severity === "hard" ? "fail" : c.severity }),
      el("span", {}, el("span", { class: "check-name", text: label(c.name) }), " ",
        el("span", { class: "check-detail", text: c.detail }))))));
}

function renderSignals() {
  const signals = state.claim.signals || [];
  return el("section", { "aria-labelledby": "signals-h" },
    el("h3", { id: "signals-h", text: `Fraud signals (${signals.length})` }),
    signals.length ? el("ul", { class: "check-list" }, signals.map((s) => el("li", {},
      el("span", { class: `pill ${s.severity === "high" ? "pill-bad" : s.severity === "medium" ? "pill-warn" : "pill-neutral"}`,
        text: s.severity }),
      el("span", {}, el("span", { class: "check-name", text: label(s.name) }), " ",
        el("span", { class: "check-detail", text: s.detail })))))
      : el("p", { class: "hint", text: "No fraud signals." }));
}

// ------------------------------------------------------------------ review form
function renderReview() {
  const c = state.claim;
  const section = el("section", { class: "review", "aria-labelledby": "review-h" }, el("h3", { id: "review-h", text: "Decision" }));
  if (c.status !== "pending_review") {
    const r = c.review || {};
    section.append(el("p", {}, "This claim is ", statusPill(c.status),
      r.decision ? ` (${label(r.decision)} by ${r.reviewer}${r.notes ? `: "${r.notes}"` : ""}).` : "."));
    return section;
  }
  const suggested = (c.review_brief || {}).recommended_action;
  const choices = ["approve", "request_info", "deny"].map((d) => el("label", { class: "choice" },
    el("input", { type: "radio", name: "decision", value: d, required: true, checked: d === suggested }),
    label(d), d === suggested ? el("span", { class: "help", text: "(suggested)" }) : null));
  const status = el("p", { class: "form-status", role: "status", "aria-live": "polite" });
  const submit = el("button", { type: "submit", class: "btn btn-primary", text: "Record decision" });
  const form = el("form", { novalidate: true },
    el("fieldset", {}, el("legend", { text: "Outcome" }), el("div", { class: "choices" }, choices)),
    el("div", { class: "form-grid" },
      el("label", {}, "Reviewer", el("input", { type: "text", name: "reviewer", required: true, maxlength: "100",
        autocomplete: "name", value: window.localStorage.getItem("claimflow.reviewer") || "" })),
      el("label", {}, "Payout override (optional)",
        el("input", { type: "number", name: "payout_override", min: "0", step: "0.01", inputmode: "decimal" }),
        el("span", { class: "help", text: c.proposed_payout
          ? `Proposed: ${money(c.proposed_payout.payable)}. Leave empty to pay the proposed amount.`
          : "No payout could be computed: an approval needs an amount here." })),
      el("label", { class: "full" }, "Notes", el("textarea", { name: "notes", maxlength: "2000" }))),
    el("div", { class: "form-actions" }, submit, status));
  form.addEventListener("submit", (ev) => submitReview(ev, form, submit, status));
  section.append(form);
  return section;
}

async function submitReview(ev, form, submit, status) {
  ev.preventDefault();
  const data = new FormData(form);
  const decision = data.get("decision");
  const reviewer = String(data.get("reviewer") || "").trim();
  const overrideRaw = String(data.get("payout_override") || "").trim();
  status.className = "form-status error";
  if (!decision) { status.textContent = "Choose an outcome."; return; }
  if (!reviewer) { status.textContent = "Enter the reviewer's name."; form.reviewer.focus(); return; }
  const override = overrideRaw === "" ? null : Number(overrideRaw);
  if (override !== null && (!Number.isFinite(override) || override < 0)) {
    status.textContent = "The payout override must be a number of 0 or more.";
    form.payout_override.focus();
    return;
  }
  const payload = { decision, reviewer, notes: String(data.get("notes") || "") };
  if (override !== null) payload.payout_override = override;
  submit.disabled = true;
  status.className = "form-status";
  status.textContent = "Saving…";
  const id = state.claim.claim_id;
  try {
    const updated = await api(`/claims/${encodeURIComponent(id)}/review`, { method: "POST", body: JSON.stringify(payload) });
    window.localStorage.setItem("claimflow.reviewer", reviewer);
    state.claim = updated;
    renderDetail();
    announce(`Decision recorded. Claim ${id} is now ${label(updated.status)}.`);
    await loadQueue();
  } catch (e) {
    status.className = "form-status error";
    status.textContent = e.status === 409 ? `Not saved: ${e.message}` : `Could not save the decision. ${e.message}`;
    submit.disabled = false;
  }
}

// ------------------------------------------------------------------ start
document.addEventListener("DOMContentLoaded", async () => {
  $("#refresh").addEventListener("click", async () => {
    await loadQueue();
    announce(`Queue refreshed: ${state.queue.length} claim${state.queue.length === 1 ? "" : "s"} waiting`);
  });
  loadHealth();
  await loadQueue();
  const wanted = decodeURIComponent(window.location.hash.slice(1));
  if (wanted) selectClaim(wanted);
});
