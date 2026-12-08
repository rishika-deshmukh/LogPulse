// LogPulse dashboard: vanilla JS + Chart.js. All log text is inserted with textContent (never innerHTML).
const $ = (id) => document.getElementById(id);
const css = (v) => getComputedStyle(document.querySelector(".viz-root")).getPropertyValue(v).trim();
const fmt = (n, d = 3) => (n === null || n === undefined || Number.isNaN(n)) ? "—"
  : (Number.isInteger(n) ? n.toLocaleString() : Number(n).toPrecision(d).replace(/\.?0+$/, ""));
const fmtTime = (ms) => new Date(ms).toISOString().slice(0, 16).replace("T", " ");

let state = { run: "", insights: null, ds: null, charts: {} };

async function getJSON(url, opts) {
  const r = await fetch(url, opts);
  if (!r.ok) throw new Error(`${url}: ${r.status} ${(await r.text()).slice(0, 200)}`);
  return r.json();
}

function el(tag, props = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") e.className = v; else if (k === "text") e.textContent = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v); else e.setAttribute(k, v);
  }
  for (const k of kids) if (k !== null && k !== undefined) e.append(k.nodeType ? k : document.createTextNode(String(k)));
  return e;
}

function table(cols, rows, { numeric = [], onclick = null, highlight = null } = {}) {
  const t = el("table");
  t.append(el("thead", {}, el("tr", {}, ...cols.map((c) => el("th", { class: numeric.includes(c) ? "num" : "", text: c })))));
  const tb = el("tbody");
  rows.forEach((r, i) => {
    const tr = el("tr", { class: [onclick ? "click" : "", highlight && highlight(r) ? "hl" : ""].join(" ") });
    r.cells.forEach((c, j) => tr.append(el("td", { class: numeric.includes(cols[j]) ? "num" : "" }, c)));
    if (onclick) tr.addEventListener("click", () => { t.querySelectorAll("tr.sel").forEach((x) => x.classList.remove("sel")); tr.classList.add("sel"); onclick(r, i); });
    tb.append(tr);
  });
  t.append(tb);
  return t;
}

const niceName = (d) => d.dataset.startsWith("upload_") && d.source_files.length
  ? d.source_files[0].split(/[\\/]/).pop().replace(/^upload_[0-9a-f]+_/, "") : ({ bgl: "BGL", openstack: "OpenStack", hdfs: "HDFS" }[d.dataset] || d.dataset);

const DETECTOR_NAMES = { static_threshold: "Fixed error threshold (baseline)", zscore_band: "Sudden jump only",
  isolation_forest: "Unusual-mix model only", novel_template: "New error message only", hybrid: "LogPulse (combined)",
  robust_zscore: "Outlier rule only" };
const SIGNAL_NAMES = { error_count: "error lines", warn_count: "warnings", failure_count: "failure messages",
  security_count: "security events", timeout_count: "timeouts", restart_count: "restarts", slow_request_count: "slow requests",
  slow_op_count: "slow operations", p95_latency_ms: "request latency (ms)", log_count: "total lines",
  novel_error_templates: "new error messages", isolation_forest_outlier_score: "unusual mix of activity",
  isolation_forest_score: "unusual mix of activity", js_divergence: "shift in message types",
  dur_spawn_s: "VM start-up time (s)", dur_build_s: "VM build time (s)", dur_deallocate_s: "VM tear-down time (s)" };
const strength = (z) => z === null || z === undefined ? "" : z >= 10 ? " (extremely high)" : z >= 5 ? " (far above normal)" : " (above normal)";
function describe(a) {
  const parts = a.signals.filter((s) => !/isolation_forest|js_divergence/.test(s.name) || a.signals.length === 1)
    .slice(0, 3).map((s) => /isolation_forest|js_divergence/.test(s.name) ? SIGNAL_NAMES[s.name]
      : `${fmt(s.value)} ${SIGNAL_NAMES[s.name] || s.name}${strength(s.z_score)}`);
  const m = a.summary.match(/ in (\d+) lines/);
  return (m ? `${Number(m[1]).toLocaleString()} lines: ` : "") + (parts.join(", ") || a.summary);
}

function showError(msg) { const e = $("err"); e.hidden = false; e.textContent = msg; }

// ------------------------------------------------------------------ loading
async function loadRun(run) {
  state.run = run;
  $("err").hidden = true;
  const q = run ? `?run=${run}` : "";
  $("cpLink").href = `/api/checkpoint${q}`;
  try {
    state.insights = await getJSON(`/api/insights${q}`);
  } catch (e) {
    showError("No report yet. Run `logpulse run openstack bgl` (or upload a file below). " + e.message);
    return;
  }
  const sel = $("dsSel");
  sel.replaceChildren(...state.insights.datasets.map((d) => el("option", { value: d.dataset, text: niceName(d) })));
  renderGlobal();
  await loadDataset(sel.value);
}

function renderGlobal() {
  const ins = state.insights;
  const ul = $("verdicts");
  ul.replaceChildren(...ins.summary.split("\n").filter(Boolean).map((s) =>
    el("li", { class: /NO early|WORSE|too few|only \d+ labelled/.test(s) ? "warn" : "", text: s })));
  $("narrative").hidden = !ins.narrative;
  $("narrative").textContent = ins.narrative || "";
  $("narrNote").hidden = !ins.narrative;
  $("trace").replaceChildren(table(["agent", "status", "seconds", "LLM", "grounded"],
    ins.trace.map((t) => ({ cells: [t.agent, t.status,
      fmt((new Date(t.finished_at) - new Date(t.started_at)) / 1000, 3),
      t.llm_provider || (t.llm_used ? "yes" : "no"), t.grounding_passed === null ? "—" : String(t.grounding_passed)] })),
    { numeric: ["seconds"] }));
}

function renderRecs(box, recs, empty) {
  if (!recs) { box.replaceChildren(el("p", { class: "muted", text: "Not available for this report (made before recommendations were added)." })); return; }
  if (!recs.length) { box.replaceChildren(el("p", { class: "muted", text: empty })); return; }
  box.replaceChildren(...recs.map((r) => {
    const [title, rest] = [r.action.split(":")[0], r.action.slice(r.action.indexOf(":") + 1)];
    const steps = rest.split(/\s*\d+\.\s+/).filter(Boolean);
    const e = r.evidence[0];
    return el("div", { class: "rec" },
      el("div", { class: "hd" }, el("span", { text: title }), el("span", { class: "pct", text: `${Math.round(r.confidence * 100)}% · ${r.playbook_id}` })),
      el("ol", {}, ...steps.map((st) => el("li", { text: st }))),
      el("p", { class: "sub", text: r.expected_impact }),
      e ? el("p", { class: "sub" }, "Matched line: ", el("code", { text: `${e.source_file.split(/[\\/]/).pop()}:${e.line_no}` }), ` ${e.raw.slice(0, 160)}`) : null);
  }));
}

$("askForm").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const q = $("askQ").value.trim();
  if (!q || !state.ds) return;
  const out = $("askOut"), ds = state.ds;
  out.replaceChildren(el("p", { class: "muted", text: "Thinking…" }));
  try {
    const r = await getJSON("/api/ask", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: q, dataset: ds, run: state.run || null, no_llm: $("upNoLlm").checked }) });
    if (state.ds !== ds) return;
    const kids = [el("p", { class: "narrative", text: r.answer }),
      el("p", { class: "sub", text: (r.llm ? `Written by AI (${r.llm_provider}) from these facts only; numbers checked.` : "Built directly from the report (no AI).")
        + ` Looked at: ${r.tools.join(", ")}.` })];
    if (r.evidence.length) {
      const pre = el("pre");
      r.evidence.forEach((e) => pre.append(el("span", { class: "ln" }, el("span", { class: "no", text: `${e.source_file.split(/[\\/]/).pop()}:${e.line_no}` }), e.raw)));
      kids.push(el("h3", { text: "Lines behind the answer" }), pre);
    }
    out.replaceChildren(...kids);
  } catch (e) { out.replaceChildren(el("p", { class: "muted", text: e.message })); }
});

function resetDetail() {
  state.pick = (state.pick || 0) + 1;  // invalidates any evidence request still in flight
  $("evidence").replaceChildren(el("p", { class: "muted", text: "Click a flagged problem to see its log lines and what they mean." }));
  $("incDetail").replaceChildren(el("p", { class: "muted", text: "Select an incident." }));
}

async function loadDataset(name) {
  state.ds = name;
  resetDetail();
  const ins = state.insights;
  const prof = ins.datasets.find((d) => d.dataset === name);
  let win = null, anoms = [];
  try { win = await getJSON(`/api/datasets/${name}/windows`); } catch (e) { showError(e.message); }
  try { anoms = await getJSON(`/api/datasets/${name}/anomalies?limit=2000`); } catch (e) { /* none */ }
  renderTiles(prof, win, anoms);
  const tk = (ins.takeaways || {})[name] || [];
  $("tkTitle").textContent = `What we understand from ${niceName(prof)}`;
  $("takeaways").replaceChildren(...(tk.length ? tk.map((t) => el("li", { text: t }))
    : [el("li", { class: "muted", text: "Not available for this report (made before this feature). Re-run or re-upload." })]));
  if (win) { renderCharts(win); readCharts(win); } else { $("volRead").textContent = ""; $("errRead").textContent = ""; }
  renderValidation(name);
  state.anoms = anoms;
  renderAnomalies(name, anoms);
  renderRisks(name);
  renderWarnings(name);
  renderIncidents(name);
  renderPrediction(name);
  renderRecs($("recs"), (state.insights.recommendations || {})[name], "No playbook matches this log's trouble lines.");
  $("askOut").replaceChildren();
}

// ------------------------------------------------------------------ tiles
function renderTiles(prof, win, anoms) {
  const scores = state.insights.detection_scores.filter((s) => s.dataset === prof.dataset);
  const hy = scores.find((s) => s.detector === "hybrid" && s.level === "window");
  const st = scores.find((s) => s.detector === "static_threshold");
  const he = scores.find((s) => s.detector === "hybrid" && s.level === "entity");
  const real = win ? win.classification.filter((c) => c === "REAL_ANOMALY").length : 0;
  const benign = win ? win.classification.filter((c) => c === "BENIGN_TRAFFIC_SPIKE").length : 0;
  const ent = anoms.filter((a) => a.detector === "entity_profile").length;
  const tiles = [
    ["Log lines", fmt(prof.total_lines), `${fmt(prof.unparsed_lines)} unreadable lines`],
    ["Distinct message types", fmt(prof.template_count), `${fmt(prof.entity_count)} distinct sources`],
    ["Problems flagged", fmt(real + ent), ent ? `${real} time periods · ${ent} individual items` : "time periods with a real rise in trouble"],
    ["Volume-only changes", fmt(benign), "busy or quiet periods, not alerted"],
  ];
  if (hy) tiles.push(["Detection score (F1)", fmt(hy.f1, 2), `fixed threshold: ${fmt(st ? st.f1 : null, 2)} · precision ${fmt(hy.precision, 2)} · recall ${fmt(hy.recall, 2)}`],
    ["Incidents caught", `${hy.incidents_detected}/${hy.incidents_total}`, `median ${fmt(Math.abs(hy.median_lead_time_min), 2)} min ${hy.median_lead_time_min > 0 ? "before" : "after"} onset`]);
  if (he) tiles.push(["Faulty items: precision / recall", `${fmt(he.precision, 2)} / ${fmt(he.recall, 2)}`, `${he.tp} found · ${he.fp} false alarm · ${he.fn} missed`]);
  $("tiles").replaceChildren(...tiles.map(([l, v, d]) => el("div", { class: "tile" }, el("div", { class: "l", text: l }), el("div", { class: "v", text: v }), el("div", { class: "d", text: d }))));
}

// ------------------------------------------------------------------ charts
const unitText = (s) => (s >= 86400 && s % 86400 === 0 ? `${s / 86400} d` : s >= 3600 && s % 3600 === 0 ? `${s / 3600} h` : s >= 60 ? `${Math.round(s / 60)} min` : `${s} s`);

// Display-only view of the window series: group windows into ~MAX_PTS buckets (no more spiky band),
// and squeeze long stretches with no logs at all into a narrow "no logs" gap (no more half-empty chart).
function chartView(w) {
  const MAX_PTS = 240, step = w.window_s * 1000, n = w.t.length;
  const span = w.t[n - 1] - w.t[0] + step;
  const k = Math.max(1, Math.ceil(span / step / MAX_PTS));
  const bstep = k * step;
  const buckets = new Map();
  w.t.forEach((t, i) => {
    const b = w.t[0] + Math.floor((t - w.t[0]) / bstep) * bstep;
    let o = buckets.get(b);
    if (!o) buckets.set(b, (o = { t: b, vals: [], idx: [], errs: 0, n: 0, real: 0, benign: 0 }));
    o.idx.push(i); o.vals.push(w.log_count[i]); o.errs += w.error_count[i]; o.n += 1;
    if (w.classification[i] === "REAL_ANOMALY") o.real += 1;
    else if (w.classification[i] === "BENIGN_TRAFFIC_SPIKE") o.benign += 1;
  });
  let bs = [...buckets.values()].sort((a, b) => a.t - b.t);
  // a nearly empty bucket at the edge of a stretch of logs (first/last partial minutes) is merged into its neighbour,
  // so the line does not plunge to zero just because a file started or ended mid-bucket
  if (k > 1) {
    const merged = [];
    bs.forEach((b, i) => {
      const prev = merged[merged.length - 1], next = bs[i + 1];
      const near = (a, c) => a && c && Math.abs(c.t - a.t) <= bstep;
      if (b.n < k / 3 && near(prev, b)) Object.assign(prev, { idx: prev.idx.concat(b.idx), vals: prev.vals.concat(b.vals), errs: prev.errs + b.errs, n: prev.n + b.n, real: prev.real + b.real, benign: prev.benign + b.benign });
      else if (b.n < k / 3 && near(b, next)) Object.assign(next, { t: b.t, idx: b.idx.concat(next.idx), vals: b.vals.concat(next.vals), errs: b.errs + next.errs, n: b.n + next.n, real: b.real + next.real, benign: b.benign + next.benign });
      else merged.push(b);
    });
    bs = merged;
  }
  // typical (median) lines per window in the bucket: one partial minute cannot drag the point down
  bs.forEach((b) => { const s = [...b.vals].sort((x, y) => x - y); b.typ = s.length > 2 ? s[Math.floor(s.length / 2)] : Math.max(...s); });
  // a gap is a run of empty time longer than max(4 buckets, 3% of the span); it is drawn GAP_W wide
  const gapMin = Math.max(4 * bstep, 0.03 * span), GAP_W = Math.max(2 * bstep, 0.025 * span);
  const segs = [{ t0: bs[0].t, x0: 0 }];
  let x = 0;
  bs.forEach((b, i) => {
    if (i) {
      const d = b.t - bs[i - 1].t;
      if (d > gapMin) { x += bstep + GAP_W; segs.push({ t0: b.t, x0: x, gapFrom: bs[i - 1].t + bstep }); }
      else x += d;
    }
    b.x = x;
  });
  const xmax = x + bstep;
  const toT = (cx) => { let s = segs[0]; for (const g of segs) if (cx >= g.x0 - GAP_W) s = g; return s.t0 + (cx - s.x0); };
  const segEnd = (j) => (j + 1 < segs.length ? segs[j + 1].x0 - GAP_W - bstep : xmax - bstep);
  // ticks: start of every segment, plus evenly spaced ticks inside long segments
  const ticks = [];
  const every = xmax / 7;
  segs.forEach((g, j) => {
    const end = segEnd(j);
    ticks.push(g.x0);
    for (let v = g.x0 + every; v < end - every / 3; v += every) ticks.push(v);
  });
  return { bs, segs, bstep, k, xmax, toT, ticks, GAP_W, span };
}

// draws a hatched "no logs" band over every squeezed gap
const gapPlugin = {
  id: "lpGaps",
  beforeDatasetsDraw(chart, _a, opts) {
    const v = opts.view; if (!v) return;
    const { ctx, chartArea: a, scales: { x } } = chart;
    ctx.save();
    v.segs.slice(1).forEach((g) => {
      const l = x.getPixelForValue(g.x0 - v.GAP_W + v.bstep * 0.5), r = x.getPixelForValue(g.x0 - v.bstep * 0.5);
      ctx.fillStyle = opts.fill; ctx.fillRect(l, a.top, r - l, a.bottom - a.top);
      ctx.fillStyle = opts.ink; ctx.font = "11px system-ui, sans-serif"; ctx.textAlign = "center";
      ctx.save(); ctx.translate((l + r) / 2, a.top + 8); ctx.rotate(Math.PI / 2); ctx.textAlign = "left";
      const h = (g.t0 - g.gapFrom) / 3600e3;
      ctx.fillText(`no logs (${h >= 48 ? Math.round(h / 24) + " days" : Math.round(h) + " h"})`, 0, 4); ctx.restore();
    });
    ctx.restore();
  },
};

function baseOptions(yTitle, v) {
  const grid = css("--grid"), ink = css("--text-secondary");
  const short = v.span < 4 * 86400e3;
  return {
    animation: false, responsive: true, maintainAspectRatio: false, parsing: false, normalized: true,
    interaction: { mode: "nearest", axis: "x", intersect: false },
    plugins: {
      lpGaps: { view: v, fill: css("--grid"), ink },
      legend: { labels: { color: ink, usePointStyle: true, boxWidth: 8 } },
      tooltip: { callbacks: { title: (it) => it.length ? `${fmtTime(v.toT(it[0].parsed.x))} UTC` + (v.k > 1 ? ` (+${unitText(v.bstep / 1000)})` : "") : "",
        label: (it) => (it.raw && it.raw.lab) || `${it.dataset.label}: ${fmt(it.parsed.y)}` } },
    },
    scales: {
      x: { type: "linear", min: 0, max: v.xmax, grid: { color: grid },
        afterBuildTicks: (ax) => { ax.ticks = v.ticks.map((value) => ({ value })); },
        ticks: { color: ink, autoSkip: true, maxRotation: 0, callback: (cx) => { const s = fmtTime(v.toT(cx)); return short ? s.slice(5, 16) : s.slice(0, 10); } } },
      y: { beginAtZero: true, grid: { color: grid }, ticks: { color: ink }, title: { display: true, text: yTitle, color: ink },
        afterFit: (ax) => { ax.width = 72; } }, // same width on both charts, so their time axes line up
    },
  };
}

function renderCharts(w) {
  if (typeof Chart === "undefined") { showError("Chart.js could not load (offline?). Tables below still work."); return; }
  for (const c of Object.values(state.charts)) c.destroy();
  const v = chartView(w);
  state.win = w; state.view = v;
  const unit = unitText(w.window_s), per = unitText(v.bstep / 1000);
  // average lines per window inside each bucket; break the line at squeezed gaps
  const line = [];
  v.bs.forEach((b, i) => {
    if (i && v.segs.some((g) => g.t0 === b.t)) line.push({ x: b.x - v.GAP_W / 2, y: null });
    line.push({ x: b.x, y: b.typ, lab: v.k > 1 ? `typical ${fmt(b.typ)} lines per ${unit} (range ${fmt(Math.min(...b.vals))}–${fmt(Math.max(...b.vals))})` : null });
  });
  const real = v.bs.filter((b) => b.real).map((b) => ({ x: b.x, y: b.typ, lab: `problem flagged: ${b.real} slot${b.real > 1 ? "s" : ""} of ${unit}` }));
  const benign = v.bs.filter((b) => !b.real && b.benign).map((b) => ({ x: b.x, y: b.typ, lab: `benign (traffic only): ${b.benign} slot${b.benign > 1 ? "s" : ""}` }));
  $("volTitle").textContent = v.k > 1 ? `Log volume over time (typical lines per ${unit}, one point per ${per})` : `Log volume over time (lines per ${unit})`;
  state.charts.vol = new Chart($("volChart"), {
    type: "line",
    data: { datasets: [
      { label: "log lines", data: line, borderColor: css("--series-1"), borderWidth: 2, pointRadius: 0, tension: 0.25, spanGaps: false },
      { type: "scatter", label: "problem flagged", data: real, pointStyle: "rectRot", pointRadius: 6, pointHoverRadius: 8,
        backgroundColor: css("--critical"), borderColor: css("--surface-1"), borderWidth: 2 },
      { type: "scatter", label: "benign (traffic only)", data: benign, pointRadius: 4, pointHoverRadius: 6,
        backgroundColor: css("--neutral"), borderColor: css("--surface-1"), borderWidth: 2 },
    ] },
    options: { ...baseOptions(v.k > 1 ? `lines per ${unit}` : "lines", v), onClick: chartClick, onHover: pointerOnHover },
    plugins: [gapPlugin],
  });
  const eo = baseOptions(`error lines per ${per}`, v);
  eo.plugins.legend.display = false;
  eo.onClick = chartClick; eo.onHover = pointerOnHover;
  state.charts.err = new Chart($("errChart"), {
    type: "bar",
    data: { datasets: [{ label: `error/fatal lines in ${per}`, data: v.bs.map((b) => ({ x: b.x, y: b.errs })),
      backgroundColor: v.bs.map((b) => (b.real ? css("--critical") : css("--series-2"))),
      barPercentage: 1, categoryPercentage: 1, minBarLength: 0 }] },
    options: eo,
    plugins: [gapPlugin],
  });
  // table view (exact values): only slots the anomaly detector looked at closely; click a row for the why
  const rows = w.t.map((t, i) => ({ i, t })).filter(({ i }) => w.classification[i])
    .map(({ i, t }) => ({ i, cells: [fmtTime(t), fmt(w.log_count[i]), fmt(w.error_count[i]),
      el("span", { class: `sev ${w.classification[i] === "REAL_ANOMALY" ? "HIGH" : "LOW"}`, text: CLASS_TEXT[w.classification[i]] || w.classification[i] }),
      fmt(w.score[i], 2)] }));
  $("volTable").replaceChildren(el("p", { class: "sub", text: "Click a row to see why it was flagged, or why it is not an error." }),
    table(["window (UTC)", "lines", "errors", "verdict", "score"], rows, { numeric: ["lines", "errors", "score"], onclick: (r) => showWindowWhy(r.i) }));
}

const CLASS_TEXT = { REAL_ANOMALY: "problem (alerted)", BENIGN_TRAFFIC_SPIKE: "busy only, not an error" };
const median = (a) => { const s = [...a].sort((x, y) => x - y); return s.length ? s[Math.floor(s.length / 2)] : 0; };

function pointerOnHover(evt, els) { evt.native.target.style.cursor = "pointer"; }

// click on either chart: find the bucket under the mouse and explain its most important slot
function chartClick(evt, _els, chart) {
  const v = state.view, w = state.win;
  if (!v || !w) return;
  const cx = chart.scales.x.getValueForPixel(evt.x);
  let b = v.bs[0];
  for (const x of v.bs) if (Math.abs(x.x - cx) < Math.abs(b.x - cx)) b = x;
  const pick = b.idx.find((i) => w.classification[i] === "REAL_ANOMALY")
    ?? b.idx.find((i) => w.classification[i] === "BENIGN_TRAFFIC_SPIKE")
    ?? b.idx.reduce((m, i) => (w.error_count[i] > w.error_count[m] ? i : m), b.idx[0]);
  showWindowWhy(pick, b);
}

// explain one time slot in the evidence panel: real problem -> full evidence; busy-only -> "not an error"; else normal
function showWindowWhy(i, bucket = null) {
  const w = state.win, name = state.ds, box = $("evidence");
  if (!w) return;
  const t = w.t[i], cls = w.classification[i];
  const unit = unitText(w.window_s);
  const mL = median(w.log_count), mE = median(w.error_count);
  const slot = `${fmtTime(t)} UTC (${unit} slot)`;
  box.scrollIntoView({ behavior: "smooth", block: "nearest" });
  if (cls === "REAL_ANOMALY") {
    const pickA = (list) => {
      const c = list.filter((a) => a.classification === "REAL_ANOMALY" && !a.entity_ids.length && Date.parse(a.window_start) === t);
      return c.find((x) => x.detector === "hybrid") || c[0];
    };
    let a = pickA(state.anoms || []);
    if (!a) {  // not among the top ones loaded: ask the API for this exact slot
      const pick = state.pick = (state.pick || 0) + 1;
      box.replaceChildren(el("p", { class: "muted", text: "Loading…" }));
      getJSON(`/api/datasets/${name}/anomalies?classification=REAL_ANOMALY&limit=50&window_start=${encodeURIComponent(new Date(t).toISOString().slice(0, 16))}`)
        .then((list) => {
          if (pick !== state.pick || state.ds !== name) return;
          const found = pickA(list);
          if (found) { showEvidence(name, found); return; }
          // no stored record for this slot (only the top-scored ones are kept): explain the slot directly
          return getJSON(`/api/datasets/${name}/explain_window?start_ms=${t}&window_s=${w.window_s}`).then((ex) => {
            if (pick !== state.pick || state.ds !== name) return;
            const why = el("div", { class: "why" });
            renderWhy(why, ex);
            const kids = [el("p", {}, el("strong", { text: `Problem · ${slot}` }), ` — ${fmt(w.log_count[i])} lines, ${fmt(w.error_count[i])} error lines`),
              el("p", { class: "sub", text: "Flagged by the anomaly detector agent (lower-scored, so it is not in the Flagged problems list)." }), why];
            const ex1 = ex.messages.map((m) => m.example).filter(Boolean);
            if (ex1.length) {
              const pre = el("pre");
              ex1.forEach((e) => pre.append(el("span", { class: "ln" }, el("span", { class: "no", text: `${e.source_file.split(/[\\/]/).pop()}:${e.line_no}` }), e.raw)));
              kids.push(el("h3", { text: "Example log lines" }), pre);
            }
            box.replaceChildren(...kids);
          });
        }).catch((e) => { if (pick === state.pick) box.replaceChildren(el("p", { class: "muted", text: e.message })); });
      return;
    }
    showEvidence(name, a);
    return;
  }
  state.pick = (state.pick || 0) + 1;
  if (cls === "BENIGN_TRAFFIC_SPIKE") {
    box.replaceChildren(el("div", { class: "notbad" },
      el("p", {}, el("strong", { text: `Not an error · ${slot}` })),
      el("p", { text: `Something about this slot looked unusual to the detectors: the amount of logging (${fmt(w.log_count[i])} lines, ` +
        `${w.log_count[i] > mL ? "more than" : w.log_count[i] < mL ? "less than" : "about"} the usual ${fmt(mL)}) or the mix of messages. ` +
        `But error lines were ${fmt(w.error_count[i])} (normal about ${fmt(mE)}) and warnings ${fmt(w.warn_count[i])}: nothing went wrong.` }),
      el("p", { text: "The anomaly detector agent checks exactly this. If only the amount or mix of logging changes and errors, failures and security events do not rise, " +
        "it labels the slot \"benign traffic spike\" (unusual, but not broken) and does not alert anyone." }),
      el("p", { class: "sub", text: "It is shown on the chart in grey so you can see the detector looked at it and ruled it out. Typical reasons: a scheduled job, a backup, a burst of normal requests." })));
    return;
  }
  const n = bucket ? bucket.idx.length : 1;
  box.replaceChildren(el("p", {}, el("strong", { text: `Nothing flagged · ${slot}` })),
    el("p", { text: `${fmt(w.log_count[i])} lines and ${fmt(w.error_count[i])} error lines, close to normal (about ${fmt(mL)} lines and ${fmt(mE)} errors per ${unit}). ` +
      (n > 1 ? `None of the ${n} slots in this point was flagged.` : "") }));
}

// ------------------------------------------------------------------ tables
function renderValidation(name) {
  const s = state.insights.detection_scores.filter((x) => x.dataset === name);
  if (!s.length) { $("valTable").replaceChildren(el("p", { class: "muted", text: "No ground-truth labels for this dataset: detections are unvalidated." })); return; }
  const win = s.filter((x) => x.level === "window"), ent = s.filter((x) => x.level === "entity");
  const parts = [];
  if (win.length) parts.push(table(["method", "precision", "recall", "F1", "false alarms/day", "incidents caught", "early warnings", "expected by chance", "median lead min"],
    win.map((x) => ({ d: x, cells: [DETECTOR_NAMES[x.detector] || x.detector, fmt(x.precision, 2), fmt(x.recall, 2), fmt(x.f1, 2), fmt(x.false_alarms_per_day, 2),
      `${x.incidents_detected}/${x.incidents_total}`, fmt(x.incidents_warned_early), fmt(x.early_warnings_expected_by_chance), fmt(x.median_lead_time_min, 2)] })),
    { numeric: ["precision", "recall", "F1", "false alarms/day", "early warnings", "expected by chance", "median lead min"], highlight: (r) => r.d.detector === "hybrid" }));
  if (ent.length) parts.push(table(["method (per item)", "precision", "recall", "F1", "found", "false alarms", "missed", "items tested"],
    ent.map((x) => ({ d: x, cells: [DETECTOR_NAMES[x.detector] || x.detector, fmt(x.precision, 2), fmt(x.recall, 2), fmt(x.f1, 2), x.tp, x.fp, x.fn, x.windows_evaluated] })),
    { numeric: ["precision", "recall", "F1", "found", "false alarms", "missed", "items tested"], highlight: (r) => r.d.detector === "hybrid" }));
  $("valTable").replaceChildren(accuracyReading(win, ent), ...parts, accuracyGlossary(win.length > 0, ent.length > 0));
}

// plain-English reading of the accuracy tables, built only from the numbers in them
function accuracyReading(win, ent) {
  const pct = (v) => `${Math.round(100 * v)}%`;
  const lines = [];
  const h = win.find((x) => x.detector === "hybrid"), base = win.find((x) => x.detector === "static_threshold");
  if (h) {
    lines.push(`In the test period there were ${fmt(h.incidents_total)} real incidents (marked in the dataset's own labels). `
      + `LogPulse raised an alarm during ${fmt(h.incidents_detected)} of them. When it raised an alarm, it was a real problem ${pct(h.precision)} of the time, `
      + `and it gave about ${Number(h.false_alarms_per_day).toFixed(1)} false alarms per day.`);
    if (base) lines.push(`For comparison, the usual approach of "alert when error lines go above a fixed number" caught only ${fmt(base.incidents_detected)} of ${fmt(base.incidents_total)}. `
      + `Its overall score (F1) is ${fmt(base.f1, 2)} against ${fmt(h.f1, 2)} for LogPulse` + (base.f1 > 0 ? `, about ${Math.round(h.f1 / base.f1)}x better.` : "."));
    const lead = h.median_lead_time_min;
    if (lead != null) lines.push(lead < 0
      ? `Timing: it usually fires about ${(-lead).toFixed(1)} min after an incident has started, so it is a fast detector, not a forecast.`
      : `Timing: it usually fires about ${Number(lead).toFixed(1)} min before an incident starts.`);
    if (h.early_warnings_expected_by_chance != null) lines.push(h.incidents_warned_early > 1.2 * h.early_warnings_expected_by_chance
      ? `It warned before ${fmt(h.incidents_warned_early)} incidents started, more than the ${fmt(h.early_warnings_expected_by_chance)} that random alarms would get, so it shows some early-warning value.`
      : `It warned before ${fmt(h.incidents_warned_early)} incidents started, but random alarms at the same rate would get about ${fmt(h.early_warnings_expected_by_chance)}. So those early warnings are luck, and we do not claim it predicts.`);
  }
  const e = ent.find((x) => x.detector === "hybrid");
  if (e) {
    lines.push(`Per item: it checked ${fmt(e.windows_evaluated)} items (for example virtual machines). Of the ${fmt(e.tp + e.fn)} known faulty ones it found ${fmt(e.tp)} and missed ${fmt(e.fn)}; `
      + `it also flagged ${fmt(e.fp)} healthy item${e.fp === 1 ? "" : "s"} by mistake. So ${pct(e.precision)} of its flags were right, and it found ${pct(e.recall)} of the faulty items.`);
    if (e.tp + e.fn < 20) lines.push(`Only ${fmt(e.tp + e.fn)} faulty items are labelled here, so treat this as a small check, not a final score.`);
  }
  return el("div", { class: "read" }, el("strong", { text: "What this means: " }), ...lines.map((t) => el("p", { text: t })));
}

function accuracyGlossary(hasWin, hasEnt) {
  const items = [
    ["precision", "of all the alarms it raised, the share that were real problems (higher = fewer false alarms)."],
    ["recall", "of all the real problems, the share it caught (higher = fewer misses)."],
    ["F1", "one score that balances precision and recall, from 0 (useless) to 1 (perfect)."],
  ];
  if (hasWin) items.push(
    ["false alarms/day", "how many times a day it would wake someone up for nothing."],
    ["incidents caught", "real incidents during which it raised at least one alarm."],
    ["early warnings", "incidents where the alarm came before the incident started."],
    ["expected by chance", "early warnings that random alarms, fired just as often, would also get. If early warnings are not clearly above this, it is not predicting."],
    ["median lead min", "typical minutes between alarm and incident start. Negative = the alarm came after the start."]);
  if (hasEnt) items.push(["found / false alarms / missed", "faulty items it caught, healthy items it wrongly flagged, faulty items it missed."]);
  items.push(["highlighted row", "LogPulse, which combines all the single methods listed above it."]);
  return el("details", { class: "muted" }, el("summary", { text: "How to read these columns" }),
    el("ul", {}, ...items.map(([k, v]) => el("li", {}, el("strong", { text: `${k}: ` }), v))));
}

function renderAnomalies(name, anoms) {
  const real = anoms.filter((a) => a.classification === "REAL_ANOMALY").slice(0, 100);
  if (!real.length) { $("anomTable").replaceChildren(el("p", { class: "muted", text: "No problems flagged." })); return; }
  $("anomTable").replaceChildren(table(["severity", "when (UTC) / item", "what happened"],
    real.map((a) => ({ a, cells: [el("span", { class: `sev ${a.severity}`, text: a.severity }),
      a.entity_ids.length ? a.entity_ids[0].slice(0, 18) : a.window_start.slice(0, 16).replace("T", " "), describe(a)] })),
    { onclick: (r) => showEvidence(name, r.a) }));
}

async function showEvidence(name, a) {
  const box = $("evidence");
  const pick = state.pick = (state.pick || 0) + 1;
  const live = () => pick === state.pick && state.ds === name;
  box.replaceChildren(el("p", { class: "muted", text: "Loading…" }));
  const parts = [el("p", {}, el("strong", { text: `${a.severity[0] + a.severity.slice(1).toLowerCase()} · ${a.entity_ids.length ? a.entity_ids[0] : a.window_start.slice(0, 16).replace("T", " ") + " UTC"}` }), ` — ${describe(a)}`)];
  const why = el("div", { class: "why" });
  parts.push(why);
  let ex = null;
  try { ex = await getJSON(`/api/datasets/${name}/explain?anomaly_id=${encodeURIComponent(a.anomaly_id)}&llm=false`); } catch (e) { /* older run */ }
  if (ex) renderWhy(why, ex);
  for (const e of a.evidence) {
    try {
      const r = await getJSON(`/api/datasets/${name}/evidence?source_file=${encodeURIComponent(e.source_file)}&line_no=${e.line_no}&context=2`);
      const pre = el("pre");
      for (const l of r.lines) pre.append(el("span", { class: `ln${l.cited ? " cited" : ""}` }, el("span", { class: "no", text: `${l.line_no}` }), l.raw));
      const ok = r.lines.find((l) => l.cited)?.raw === e.raw;
      parts.push(el("p", { class: "sub" }, el("code", { text: `${e.source_file}:${e.line_no}` }), ok ? "  ✓ matches stored line" : "  ✗ MISMATCH with stored line"), pre);
    } catch (err) { parts.push(el("p", { class: "muted", text: err.message })); }
  }
  if (!live()) return;
  parts.splice(2, 0, el("h3", { text: "The log lines" }));
  box.replaceChildren(...parts);
  if (ex && !$("upNoLlm").checked) {  // AI paragraph arrives later; deterministic text is already on screen
    try {
      const ai = await getJSON(`/api/datasets/${name}/explain?anomaly_id=${encodeURIComponent(a.anomaly_id)}&llm=true`);
      if (live() && ai.narrative) why.prepend(el("p", { class: "narrative", text: ai.narrative }),
        el("p", { class: "sub", text: "Written by AI from the facts below; numbers checked." }));
    } catch (e) { /* deterministic text stays */ }
  }
}

function renderWhy(box, ex) {
  const kids = [el("h3", { text: "What this means" }), el("p", {}, el("strong", { text: ex.headline }))];
  if (ex.stood_out && ex.stood_out.length) kids.push(el("p", { class: "sub", text: "What stood out: " + ex.stood_out.join("; ") }));
  if (ex.likely_cause) kids.push(el("p", {}, el("strong", { text: "Likely cause: " }), ex.likely_cause));
  if (ex.what_to_check) kids.push(el("p", {}, el("strong", { text: "Check first: " }), ex.what_to_check));
  if (ex.messages.length) {
    kids.push(table(["message", "lines", "vs normal", "what it means"],
      ex.messages.map((m) => ({ cells: [el("span", { title: m.message, text: m.title }), fmt(m.count), m.vs_normal || "—", m.meaning] })),
      { numeric: ["lines"] }));
  }
  kids.push(el("p", { class: "sub", text: ex.caveat }));
  box.replaceChildren(...kids);
}

function renderRisks(name) {
  const r = state.insights.entity_risks.filter((x) => x.dataset === name).slice(0, 25);
  $("riskTable").replaceChildren(r.length ? table(["entity", "type", "risk", "anomaly hits", "errors", "lines"],
    r.map((x) => ({ cells: [x.entity_id, x.entity_type, el("span", { class: `sev ${x.risk_indicator}`, text: x.risk_indicator }), fmt(x.anomaly_count), fmt(x.error_count), fmt(x.line_count)] })),
    { numeric: ["anomaly hits", "errors", "lines"] }) : el("p", { class: "muted", text: "No sources identified." }));
}

function renderWarnings(name) {
  const hy = state.insights.detection_scores.find((s) => s.dataset === name && s.detector === "hybrid" && s.level === "window");
  const w = state.insights.early_warnings.filter((x) => x.anomaly_id.startsWith(name + "-"));
  const kids = [];
  if (hy && hy.early_warnings_expected_by_chance !== null)
    kids.push(el("p", {}, `${hy.incidents_warned_early} early warnings vs ${fmt(hy.early_warnings_expected_by_chance)} expected by chance. `,
      el("strong", { text: hy.incidents_total < 20 ? "Too few incidents to judge." : hy.incidents_warned_early > hy.early_warnings_expected_by_chance ? "Above chance." : "Not above chance: it detects problems, it does not yet predict them." })));
  if (!w.length) kids.push(el("p", { class: "muted", text: "No early warnings for this dataset." }));
  else kids.push(table(["warning (UTC)", "lead min", "first alert line"], w.slice(0, 30).map((x) => ({ cells: [
    (x.warning_ts || "").slice(0, 16).replace("T", " "), fmt(x.lead_time_minutes, 3),
    x.evidence.length ? `${x.evidence[0].source_file}:${x.evidence[0].line_no}` : "—"] })), { numeric: ["lead min"] }));
  $("warnings").replaceChildren(...kids);
}

// ------------------------------------------------------------------ "how to read this chart" (computed from the data shown)
function readCharts(w) {
  const n = w.t.length, step = w.window_s;
  const unit = step >= 3600 ? `${step / 3600} h` : step >= 60 ? `${step / 60} min` : `${step} s`;
  const argmax = (a) => a.reduce((b, v, i) => (v > a[b] ? i : b), 0);
  const med = (a) => { const s = [...a].sort((x, y) => x - y); return s[Math.floor(s.length / 2)] || 0; };
  const real = w.classification.map((c, i) => c === "REAL_ANOMALY" ? i : -1).filter((i) => i >= 0);
  const benign = w.classification.filter((c) => c === "BENIGN_TRAFFIC_SPIKE").length;
  const pv = argmax(w.log_count), mv = med(w.log_count);
  let v = `What it shows: normally about ${fmt(mv)} lines per ${unit}. The busiest slot was ${fmtTime(w.t[pv])} UTC with ${fmt(w.log_count[pv])} lines`
    + (mv ? ` (${Math.round(w.log_count[pv] / mv).toLocaleString()}x normal)` : "") + `. ${real.length} of ${fmt(n)} slots were flagged as real problems`;
  if (real.length) {
    const days = {};
    real.forEach((i) => { const d = fmtTime(w.t[i]).slice(0, 10); days[d] = (days[d] || 0) + 1; });
    const [d, c] = Object.entries(days).sort((a, b) => b[1] - a[1])[0];
    v += `; the most on ${d} (${c})`;
  }
  v += benign ? `. ${benign} slots changed only in volume (grey) and were not alerted, because errors did not rise with them.` : ".";
  $("volRead").textContent = v;
  const pe = argmax(w.error_count), me = med(w.error_count);
  const tot = w.error_count.reduce((a, b) => a + b, 0);
  const inReal = real.reduce((a, i) => a + w.error_count[i], 0);
  $("errRead").textContent = tot ? `What it shows: usually ${fmt(me)} error lines per ${unit}; the worst slot was ${fmtTime(w.t[pe])} UTC with ${fmt(w.error_count[pe])}. `
    + `${Math.round(100 * inReal / tot)}% of all error lines fall inside the flagged slots`
    + (inReal / tot < 0.5 ? ", so most errors are steady background noise, not incidents." : ", so the flagged slots capture most of the trouble.")
    : "What it shows: no error lines in this log.";
}

// ------------------------------------------------------------------ prediction (M8)
const ALARM_NAMES = { model: "Predictor (all signals)", model_logs_only: "Predictor (log signals only)",
  day1_detector: "Anomaly detector (no prediction model)", recent_alert_rule: "Simple rule: an alert in the last 6 h" };

async function renderPrediction(name) {
  const sc = (state.insights.prediction_scores || {})[name];
  const now = (state.insights.predictions || []).find((p) => p.dataset === name && p.incident_id.endsWith("-NOW"));
  if (state.charts.risk) { state.charts.risk.destroy(); state.charts.risk = null; }
  if (!sc) {
    $("predNow").replaceChildren(); $("predTable").replaceChildren(); $("predNotes").textContent = "";
    $("predVerdict").textContent = "Not available for this report (made before prediction was added). Re-run or re-upload.";
    $("riskWrap").hidden = true; return;
  }
  const tile = (l, v, d, cls = "") => el("div", { class: "tile" }, el("div", { class: "l", text: l }), el("div", { class: `v ${cls}`, text: v }), el("div", { class: "d", text: d }));
  const kids = [];
  if (now) {
    kids.push(tile("Risk at the end of the log", now.risk_level, `score ${fmt(now.probability, 2)}`, `lvl ${now.risk_level}`));
    kids.push(tile("Time to failure", now.estimated_ttf_minutes === null ? "not estimable" : `${fmt(now.estimated_ttf_minutes, 3)} min`,
      (now.explanation || "").replace(/^.*Time to failure: /, "")));
    if (now.predicted_failure_type) kids.push(tile("Most likely type", now.predicted_failure_type, sc.type_accuracy ? `this guess was right ${fmt(sc.type_accuracy.correct)} of ${fmt(sc.type_accuracy.incidents)} times` : "unvalidated"));
  }
  $("predNow").replaceChildren(...kids);
  $("predVerdict").textContent = sc.verdict;
  const rows = ["model", "model_logs_only", "day1_detector", "recent_alert_rule"].filter((k) => sc[k]);
  $("predTable").replaceChildren(rows.length ? table(["alarm source", "warned before", "by chance", "p-value", "alarms / day", "median lead (min)"],
    rows.map((k) => ({ k, cells: [ALARM_NAMES[k], `${sc[k].warned_early} of ${sc[k].incidents}`, fmt(sc[k].expected_by_chance, 3),
      fmt(sc[k].p_value, 2), fmt(sc[k].alarms_per_day, 3), fmt(sc[k].median_lead_min, 3)] })),
    { numeric: ["by chance", "p-value", "alarms / day", "median lead (min)"], highlight: (r) => r.k === "model" }) : el("span"));
  const notes = [];
  if (sc.model) notes.push(`Ranking quality on unseen data: ROC AUC ${fmt(sc.model.roc_auc, 3)} (0.5 = coin flip, 1 = perfect). p-value = chance that random alarms would do at least this well.`);
  if (sc.ttf) notes.push(`Time to failure was estimable for ${sc.ttf.estimable} of ${sc.ttf.warnings} warnings; it is only shown when trouble is rising on a clean, steady trend.`);
  $("predNotes").textContent = notes.join(" ");
  let r = null;
  try { r = await getJSON(`/api/datasets/${name}/risk`); } catch (e) { /* none */ }
  $("riskWrap").hidden = !(r && r.t.length);
  if (!r || !r.t.length || state.ds !== name) return;
  const ink = css("--text-secondary"), grid = css("--grid");
  state.charts.risk = new Chart($("riskChart"), {
    type: "line",
    data: { datasets: [
      { label: "risk score", data: r.t.map((t, i) => ({ x: t, y: r.risk[i] })), borderColor: css("--series-1"), borderWidth: 1, pointRadius: 0 },
      { label: "incident started", type: "scatter", data: r.onsets.map((t) => ({ x: t, y: 1.02 })), pointStyle: "triangle", rotation: 180,
        pointRadius: 4, backgroundColor: css("--critical"), borderColor: css("--critical") }] },
    options: { animation: false, maintainAspectRatio: false, parsing: false,
      plugins: { legend: { labels: { color: ink } }, tooltip: { callbacks: { title: (it) => it.length ? fmtTime(it[0].parsed.x) + " UTC" : "" } } },
      scales: { x: { type: "linear", min: r.t[0], max: r.t[r.t.length - 1], grid: { color: grid }, ticks: { color: ink, maxTicksLimit: 8, callback: (v) => fmtTime(v).slice(0, 10) } },
        y: { min: 0, max: 1.05, grid: { color: grid }, ticks: { color: ink }, title: { display: true, text: "risk score", color: ink } } } },
  });
}

// ------------------------------------------------------------------ incidents / root cause (M7)
const CONF_CLASS = { strong: "LOW", moderate: "MEDIUM", weak: "HIGH" };
const PART_NAMES = { precedence: "started first", reach: "others followed", evidence: "trouble volume", novelty: "new error message" };
const EDGE_NAMES = { temporal: "followed in time", observed: "followed + shared items", confirmed: "followed + labelled alerts", inferred: "recurring pattern" };
const ts16 = (s) => (s || "").slice(0, 16).replace("T", " ");

// Small SVG graph: nodes on a circle, arrows = "trouble in A was followed by trouble in B".
const SVGNS = "http://www.w3.org/2000/svg";
function svgEl(tag, attrs = {}, text) { const e = document.createElementNS(SVGNS, tag); for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v); if (text !== undefined) e.textContent = text; return e; }
function drawGraph(box, edges, { highlight = null, label = (e) => "" } = {}) {
  box.replaceChildren();
  if (!edges.length) return;
  const nodes = [...new Set(edges.flatMap((e) => [e.source, e.target]))].slice(0, 12);
  const W = 520, H = 300, cx = W / 2, cy = H / 2, R = Math.min(W, H) / 2 - 40;
  const pos = Object.fromEntries(nodes.map((n, i) => [n, [cx + R * Math.cos(-Math.PI / 2 + 2 * Math.PI * i / nodes.length), cy + R * Math.sin(-Math.PI / 2 + 2 * Math.PI * i / nodes.length)]]));
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Which part's trouble was followed by which" });
  const defs = svgEl("defs"), mk = svgEl("marker", { id: "arr", viewBox: "0 0 10 10", refX: "10", refY: "5", markerWidth: "7", markerHeight: "7", orient: "auto-start-reverse" });
  mk.append(svgEl("path", { d: "M0,0 L10,5 L0,10 z", fill: css("--text-secondary") })); defs.append(mk); svg.append(defs);
  const KIND = { inferred: css("--critical"), confirmed: css("--serious"), observed: css("--series-1"), temporal: css("--neutral") };
  const maxW = Math.max(...edges.map((e) => e.incidents || 1));
  for (const e of edges) {
    if (!(e.source in pos) || !(e.target in pos)) continue;
    const [x1, y1] = pos[e.source], [x2, y2] = pos[e.target];
    const dx = x2 - x1, dy = y2 - y1, L = Math.hypot(dx, dy) || 1, r = 18;
    const mx = (x1 + x2) / 2 - dy * 0.12, my = (y1 + y2) / 2 + dx * 0.12;  // curve so A->B and B->A don't overlap
    svg.append(svgEl("path", { d: `M${x1 + dx / L * r},${y1 + dy / L * r} Q${mx},${my} ${x2 - dx / L * r},${y2 - dy / L * r}`, fill: "none",
      stroke: KIND[e.kind] || css("--neutral"), "stroke-width": 1 + 3 * ((e.incidents || 1) / maxW), "marker-end": "url(#arr)", opacity: 0.85 }));
    const l = label(e); if (l) svg.append(svgEl("text", { x: mx, y: my, class: "edge-lbl", "text-anchor": "middle" }, l));
  }
  for (const n of nodes) {
    const [x, y] = pos[n];
    svg.append(svgEl("circle", { cx: x, cy: y, r: 16, fill: n === highlight ? css("--critical") : css("--surface-1"), stroke: css("--text-secondary"), "stroke-width": 1.5 }));
    svg.append(svgEl("text", { x, y: y + (y < cy ? -22 : 30), "text-anchor": "middle" }, n.length > 22 ? n.slice(0, 21) + "…" : n));
  }
  box.append(svg);
  box.append(el("p", { class: "sub", text: "Arrow A → B: trouble in A started before trouble in B. Red = recurring pattern (≥3 incidents, ≥70% same order); orange = B's lines are labelled alerts; blue = they also shared a machine/item; grey = timing only. Thicker = seen in more incidents. Order in time is not proof of cause." }));
}

function renderIncidents(name) {
  const incs = (state.insights.incidents || []).filter((i) => i.dataset === name);
  const px = (state.insights.rca_scores || {})[name] || {};
  const note = [];
  if (px.incidents !== undefined) note.push(`${fmt(px.incidents)} incidents in total, ${fmt(px.multi_node_incidents)} where more than one part was in trouble.`);
  if (px.top_cause_labelled_rate !== undefined)
    note.push(`Sanity check (no true root-cause labels exist): the chosen origin contains labelled alert lines in ${(px.top_cause_labelled_rate * 100).toFixed(1)}% of those, vs ${(px.noisiest_node_labelled_rate * 100).toFixed(1)}% for just picking the noisiest part and ${(px.random_node_labelled_rate * 100).toFixed(1)}% for a random one.`);
  const rec = ((state.insights.correlation_graph || {})[name] || []).filter((e) => e.kind === "inferred").slice(0, 4);
  if (rec.length) note.push("Recurring order: " + rec.map((e) => `${e.source} → ${e.target} (${e.incidents}×)`).join(", ") + ".");
  $("rcaNote").textContent = note.join(" ");
  const ge = ((state.insights.correlation_graph || {})[name] || []).slice(0, 16);
  if (ge.length) drawGraph($("rcaGraph"), ge, { label: (e) => `${e.incidents}×` });
  else $("rcaGraph").replaceChildren(el("p", { class: "muted", text: "Nothing to draw: no part of the system was regularly followed by another one across incidents." }));
  $("rcaHead").replaceChildren(...rcaHeadline(incs, px, rec));
  if (!incs.length) { $("incTable").replaceChildren(el("p", { class: "muted", text: "No incidents." })); return; }
  $("incTable").replaceChildren(table(["start (UTC)", "periods", "parts involved", "likely origin", "confidence"],
    incs.map((i) => ({ i, cells: [ts16(i.start), fmt(i.windows), fmt(i.involved.length), i.hypotheses[0]?.component || "—",
      el("span", { class: `sev ${CONF_CLASS[i.confidence]}`, text: i.confidence })] })),
    { numeric: ["periods", "parts involved"], onclick: (r) => showIncident(r.i) }));
}

// plain-English summary of what the correlator agent found, always on screen
function rcaHeadline(incs, px, rec) {
  if (!incs.length && px.incidents === undefined)
    return [el("p", { text: "No incidents for this log (nothing was flagged, or this report was made before the correlator existed)." })];
  const out = [];
  const total = px.incidents ?? incs.length, multi = px.multi_node_incidents ?? incs.filter((i) => i.involved.length > 1).length;
  const c = px.confidence || {};
  out.push(el("p", {}, el("strong", { text: "What the correlator found: " }),
    `${fmt(total)} incidents; ${fmt(multi)} of them involved more than one part of the system.`
    + (c.strong !== undefined ? ` Confidence of the root-cause call: ${fmt(c.strong)} strong, ${fmt(c.moderate)} moderate, ${fmt(c.weak)} weak.` : "")));
  const best = incs.find((i) => i.confidence === "strong" && i.involved.length > 1 && i.edges.length)
    || incs.find((i) => i.involved.length > 1 && i.edges.length);
  if (best) {
    const top = best.hypotheses[0]?.component, e = best.edges.find((x) => x.source === top) || best.edges[0];
    out.push(el("p", {}, el("strong", { text: "Clearest case: " }),
      `${ts16(best.start)} UTC. Trouble started in ${top}` + (e ? `, and ${e.target} followed ${fmt(e.lag_seconds, 3)} s later` : "")
      + `. Likely origin: ${top} (${best.confidence} confidence). Click it in the list below for the reasoning.`));
  }
  if (!best && multi && incs.length) {
    const kind = incs[0].node_kind === "entity" ? "separate sources (for example IP addresses or machines)" : "parts";
    out.push(el("p", {}, el("strong", { text: "Why no clear origin: " }),
      `these incidents involve several ${kind} in trouble at the same moment, with no one clearly starting before the others. `
      + "So the correlator cannot say which one started it, and it marks every call as weak instead of guessing."));
  }
  if (rec.length) out.push(el("p", {}, el("strong", { text: "Pattern that repeats: " }),
    rec.map((e) => `${e.source} → ${e.target} in ${e.incidents} incidents` + (e.consistency ? ` (${Math.round(e.consistency * 100)}% in that order)` : "")).join("; ") + "."));
  if (!multi && incs.length) {
    const parts = [...new Set(incs.map((i) => i.hypotheses[0]?.component).filter(Boolean))].slice(0, 3);
    out.push(el("p", {}, el("strong", { text: "Why there is no cause chain here: " }),
      `every incident in this log involves only one part (${parts.join(", ")}), so there is nothing that "started first and was followed by others". `
      + "The origin is simply that part, and the confidence is weak by design."));
  }
  return out;
}

function showIncident(inc) {
  const parts = [el("p", {}, el("strong", { text: `${ts16(inc.start)} → ${ts16(inc.end)} UTC` }), ` · ${inc.involved.length} part(s) involved · confidence ${inc.confidence}`)];
  parts.push(el("p", { class: "narrative", text: inc.skeptic }));
  parts.push(el("h3", { text: "Competing explanations" }));
  parts.push(table(["#", "part", "score", "breakdown", "trouble lines", "doubts"],
    inc.hypotheses.map((h) => ({ cells: [String(h.rank), h.component, fmt(h.evidence_score, 2),
      Object.entries(h.score_parts).filter(([, v]) => v > 0).map(([k, v]) => `${PART_NAMES[k] || k} ${fmt(v, 2)}`).join(", ") || "—",
      fmt(h.trouble_lines), h.reasons_against.join("; ") || "none"] })), { numeric: ["score", "trouble lines"] }));
  if (inc.edges.length) {
    parts.push(el("h3", { text: "Who followed whom" }));
    const gbox = el("div", { class: "graph" });
    drawGraph(gbox, inc.edges, { highlight: inc.hypotheses[0]?.component, label: (e) => `${Math.round(e.lag_seconds)} s` });
    parts.push(gbox);
    const ul = el("ul", { class: "verdicts" });
    inc.edges.slice(0, 12).forEach((e) => ul.append(el("li", { text: `${e.source} → ${e.target}: ${fmt(e.lag_seconds, 3)} s later (${EDGE_NAMES[e.kind] || e.kind}${e.shared_entities ? `, ${e.shared_entities} shared` : ""})` })));
    parts.push(ul);
  }
  const adv = (state.insights.incident_advice || {})[inc.incident_id];
  if (adv && adv.length) {
    parts.push(el("h3", { text: "What to do" }));
    const box = el("div");
    renderRecs(box, adv, "");
    parts.push(box);
  }
  parts.push(el("h3", { text: "Timeline (first trouble line of each part)" }));
  const pre = el("pre");
  for (const t of inc.timeline) pre.append(el("span", { class: "ln" }, el("span", { class: "no", text: `${ts16(t.ts).slice(5)} ${t.component}` }), `${t.evidence.source_file.split(/[\/]/).pop()}:${t.evidence.line_no}  ${t.evidence.raw}`));
  parts.push(pre);
  $("incDetail").replaceChildren(...parts);
}

// ------------------------------------------------------------------ upload / jobs
async function refreshJobs() {
  const jobs = await getJSON("/api/jobs");
  $("jobs").replaceChildren(...jobs.map((j) => el("div", { class: "job" },
    `${j.targets.join(", ").replace(/^upload_[0-9a-f]+_/, "")} — ${j.status}${j.error ? ": " + j.error : ""} `,
    j.status === "done" ? el("button", { class: "link", text: "open report", onclick: () => { addRunOption(j); $("runSel").value = j.id; loadRun(j.id); } }) : null)));
  return jobs;
}

function addRunOption(j) {
  if ([...$("runSel").options].some((o) => o.value === j.id)) return;
  $("runSel").append(el("option", { value: j.id, text: `Uploaded: ${j.targets[0].replace(/^upload_[0-9a-f]+_/, "")}` }));
}

async function pollJob(id) {
  for (;;) {
    const j = await getJSON(`/api/jobs/${id}`);
    await refreshJobs();
    if (j.status === "done") { addRunOption(j); $("runSel").value = j.id; await loadRun(j.id); return; }
    if (j.status === "error") return;
    await new Promise((r) => setTimeout(r, 1500));
  }
}

$("upForm").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const f = $("upFile").files[0];
  if (!f) return;
  const fd = new FormData();
  fd.append("file", f);
  try {
    const j = await getJSON(`/api/upload?no_llm=${$("upNoLlm").checked}`, { method: "POST", body: fd });
    pollJob(j.id);
  } catch (e) { showError(e.message); }
});

// charts inside a folded section were drawn at zero size: redraw them when the section opens
document.querySelectorAll("details").forEach((d) => d.addEventListener("toggle", () => {
  if (d.open) Object.values(state.charts).forEach((c) => c && c.resize());
}));

$("runSel").addEventListener("change", (e) => loadRun(e.target.value));
$("dsSel").addEventListener("change", (e) => loadDataset(e.target.value));
document.querySelectorAll("button[data-table]").forEach((b) => b.addEventListener("click", () => {
  const t = $(b.dataset.table); t.hidden = !t.hidden; b.textContent = t.hidden ? "Show table" : "Hide table";
}));

(async () => {
  try {
    const h = await getJSON("/api/health");
    $("llmBadge").textContent = h.llm_providers.length ? `LLM: ${h.llm_providers.join(" → ")}` : "LLM: off (deterministic)";
  } catch (e) { showError(e.message); }
  (await refreshJobs().catch(() => [])).filter((j) => j.status === "done").forEach(addRunOption);
  await loadRun("");
})();
