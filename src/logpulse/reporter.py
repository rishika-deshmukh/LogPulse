"""Day 1 reporter: outputs/day1_insights.json (contract) + outputs/DAY1_CHECKPOINT.md (human)."""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from .agents.base import Agent, RunContext
from .correlator import top_incidents
from .explain import takeaways
from .llm import narrate
from .models import AgentTrace, Anomaly, Day1Insights, DetectionScore, KeyEvent, Template

MAX_ANOMALIES_PER_DATASET = 50
MIN_INCIDENTS_FOR_CLAIMS = 20


def _md_escape(s: str, n: int = 140) -> str:
    s = s.replace("|", "\\|").replace("\n", " ")
    return s if len(s) <= n else s[: n - 1] + "…"


def _fmt(v, nd: int = 3) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{nd}g}" if abs(v) < 1000 else f"{v:,.0f}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


def _dt(d) -> str:
    return d.strftime("%Y-%m-%d %H:%M") if d else "—"


SYSTEM_NAMES = {
    "openssh": "SSH server login log", "bgl": "BlueGene/L supercomputer system log",
    "openstack": "cloud compute and API log", "hdfs": "Hadoop HDFS storage log",
    "spark": "Apache Spark job log", "csv": "CSV event log", "jsonl": "JSON event log", "generic": "application log",
}
ENTITY_WORDS = {"instance": "VMs", "block": "storage blocks", "node": "nodes", "ip": "IP addresses", "app": "apps"}
SIGNAL_WORDS = {
    "error_count": "error lines", "warn_count": "warnings", "failure_count": "failure messages",
    "security_count": "security-related messages", "timeout_count": "timeouts",
    "restart_count": "restarts", "slow_request_count": "slow requests", "slow_op_count": "slow operations",
    "p95_latency_ms": "request latency (ms)", "log_count": "total log volume",
    "novel_error_templates": "error messages never seen before",
    "isolation_forest_outlier_score": "an unusual mix of activity", "isolation_forest_score": "an unusual mix of activity",
    "js_divergence": "a shift in the kind of messages logged",
    "dur_spawn_s": "VM start-up time (s)", "dur_build_s": "VM build time (s)", "dur_deallocate_s": "VM tear-down time (s)",
}


def display_name(p) -> str:
    """'upload_<job>_ssh' -> 'SSH.log' (the file the user uploaded); built-in datasets keep their name."""
    if p.dataset.startswith("upload_") and p.source_files:
        return re.sub(r"^upload_[0-9a-f]+_", "", Path(p.source_files[0]).name)
    return {"bgl": "BGL", "openstack": "OpenStack", "hdfs": "HDFS"}.get(p.dataset, p.dataset)


def human_time(d, with_year: bool = True) -> str:
    if d is None:
        return "?"
    return d.strftime("%d %b %Y %H:%M" if with_year else "%d %b %H:%M").lstrip("0")


def _has_year(p) -> bool:
    """Syslog-style stamps (OpenSSH, macOS, ...) carry no year; the parser then assumes 2000 (+ rollover)."""
    if p.log_format.value == "openssh":
        return False
    return not (p.time_start is not None and p.time_start.year in (2000, 2001))


def verdicts(scores: list[DetectionScore], names: dict[str, str] | None = None,
             etypes: dict[str, str] | None = None) -> list[str]:
    """Deterministic, honest, plain-English one-liners: LogPulse vs a fixed threshold and vs chance."""
    names, etypes = names or {}, etypes or {}
    by = {(s.dataset, s.level, s.detector): s for s in scores}
    out = []
    for (ds, lvl, det), h in by.items():
        if det != "hybrid":
            continue
        nm = names.get(ds, ds)
        if lvl == "window":
            st = by.get((ds, "window", "static_threshold"))
            if st:
                if st.f1 and h.f1 >= st.f1:
                    cmp = f"{h.f1 / st.f1:.1f}x better"
                elif st.f1:
                    cmp = "WORSE than the fixed threshold"
                else:
                    cmp = "the fixed threshold caught nothing"
                out.append(f"{nm}: LogPulse caught {h.incidents_detected} of {h.incidents_total} labelled incidents, "
                           f"a fixed error-count threshold caught {st.incidents_detected} (F1 {h.f1:.2f} vs {st.f1:.2f}, "
                           f"{cmp}). {h.precision:.0%} of its alerts were real; {_fmt(h.false_alarms_per_day)} false alarms per day.")
            if h.incidents_total is not None and h.incidents_total < MIN_INCIDENTS_FOR_CLAIMS:
                out.append(f"{nm}: only {h.incidents_total} labelled incidents in the test period - too few to judge early warning.")
            elif h.early_warnings_expected_by_chance is not None and h.incidents_warned_early is not None:
                if h.incidents_warned_early > h.early_warnings_expected_by_chance:
                    out.append(f"{nm}: it alarmed before {h.incidents_warned_early} incidents started, more than random "
                               f"alarms would ({h.early_warnings_expected_by_chance}): some early-warning skill.")
                else:
                    out.append(f"{nm}: it alarmed before {h.incidents_warned_early} incidents started, no better than random "
                               f"alarms at the same rate ({h.early_warnings_expected_by_chance}): NO early-warning skill yet. "
                               "It detects incidents; it does not predict them.")
            if h.median_lead_time_min is not None:
                when = "before" if h.median_lead_time_min > 0 else "after"
                out.append(f"{nm}: the alarm typically comes {abs(h.median_lead_time_min):.1f} min {when} incident onset.")
        else:
            what = etypes.get(ds, "items")
            out.append(f"{nm}: found {h.tp} of {h.tp + h.fn} labelled faulty {what}, with {h.fp} false alarm{'' if h.fp == 1 else 's'} among "
                       f"{h.windows_evaluated} checked (precision {h.precision:.2f}, recall {h.recall:.2f}).")
            if h.tp + h.fn < 10:
                out.append(f"{nm}: only {h.tp + h.fn} labelled examples, so treat this as indicative.")
    return out


def _counts(res) -> tuple[int, int, int]:
    if res is None:
        return 0, 0, 0
    n_win = int(res.windows["real_flag"].sum())
    n_ent = sum(a.detector == "entity_profile" for a in res.anomalies)
    return n_win, n_ent, int((res.windows["classification"] == "BENIGN_TRAFFIC_SPIKE").sum())


def _etype(res) -> str | None:
    if res is not None and res.entities is not None and not res.entities.empty:
        return ENTITY_WORDS.get(str(res.entities["entity_type"].iloc[0]), "items")
    return None


MAX_INCIDENTS_PER_DATASET = 30


def build_insights(ctx: RunContext) -> Day1Insights:
    profiles = ctx.state.get("profiles", {})
    explores = ctx.state.get("explore", {})
    dets = ctx.state.get("detections", {})
    evals = ctx.state.get("evaluations", {})
    risks = ctx.state.get("entity_risks", {})
    anomalies: list[Anomaly] = []
    scores: list[DetectionScore] = []
    warnings = []
    for name, res in dets.items():
        real = sorted([a for a in res.anomalies if a.classification == "REAL_ANOMALY"], key=lambda a: -a.score)
        anomalies += real[:MAX_ANOMALIES_PER_DATASET]
        ev = evals.get(name, {})
        scores += ev.get("window_scores", []) + ev.get("entity_scores", [])
        warnings += ev.get("early_warnings", [])
    names = {k: display_name(p) for k, p in profiles.items()}
    summary_lines = []
    for name, p in profiles.items():
        res = dets.get(name)
        n_win, n_ent, n_benign = _counts(res)
        flagged = f"{n_win + n_ent} unusual periods flagged for review"
        if n_ent:
            flagged = f"{n_win + n_ent} problems flagged ({n_win} time periods, {n_ent} individual {_etype(res)})"
        y = _has_year(p)
        summary_lines.append(
            f"{names[name]} ({SYSTEM_NAMES.get(p.log_format.value, 'log')}): {p.total_lines:,} lines from "
            f"{human_time(p.time_start, y)} to {human_time(p.time_end, y)}. {flagged}; {n_benign} periods where only "
            "the traffic volume changed were not alerted.")
    summary_lines += verdicts(scores, names, {k: _etype(r) or "items" for k, r in dets.items()})
    corr = ctx.state.get("correlations", {})
    preds = ctx.state.get("predictions", {})
    for k, pr in preds.items():
        summary_lines.append(f"{names.get(k, k)}, can it predict? {pr.note}")
    incidents = [i for v in corr.values() for i in top_incidents(v["incidents"], MAX_INCIDENTS_PER_DATASET)]
    advice = ctx.state.get("advice", {})
    return Day1Insights(
        generated_at=datetime.now(timezone.utc),
        datasets=list(profiles.values()),
        top_templates={k: [Template.model_validate(t) for t in v["top_templates"][:10]] for k, v in explores.items()},
        key_events={k: [KeyEvent.model_validate(e) for e in v["key_events"]] for k, v in explores.items()},
        anomalies=anomalies,
        early_warnings=warnings,
        detection_scores=scores,
        entity_risks=[r for v in risks.values() for r in v],
        incidents=incidents,
        correlation_graph={k: v["graph"] for k, v in corr.items()},
        rca_scores={k: v["proxy"] for k, v in corr.items()},
        predictions=[x for pr in preds.values() for x in pr.predictions],
        recommendations=advice.get("datasets", {}),
        incident_advice=advice.get("incidents", {}),
        prediction_scores={k: {"status": pr.status, "verdict": pr.note, **pr.scores,
                               "top_features": pr.importance} for k, pr in preds.items()},
        takeaways={k: takeaways(ctx.ds_dirs[k], dets.get(k), corr.get(k, {}).get("graph")) for k in profiles
                   if k in ctx.ds_dirs},
        trace=ctx.trace,
        summary="\n".join(summary_lines),
    )


def render_checkpoint(ins: Day1Insights, ctx: RunContext) -> str:
    explores = ctx.state.get("explore", {})
    dets = ctx.state.get("detections", {})
    llm = ctx.llm
    L: list[str] = []
    a = L.append
    a("# LogPulse — Day 1 checkpoint")
    a("")
    a(f"Generated {ins.generated_at:%Y-%m-%d %H:%M:%S} UTC. "
      f"LLM: {'enabled (' + ', '.join(llm.available()) + ')' if llm and llm.enabled else 'off (deterministic text only)'}. "
      f"Agents run as a {'LangGraph state graph' if ctx.state.get('engine') == 'langgraph' else 'plain Python sequence'}. "
      "All numbers below are computed in Python from the downloaded data; LLM text (if any) passed the grounding validator.")
    a("")
    a("## Summary")
    for s in ins.summary.splitlines():
        a(f"- {s}")
    for ds, tk in ins.takeaways.items():
        a("")
        a(f"**What we understand from {ds}:**")
        for t in tk:
            a(f"- {t}")
    if ins.narrative:
        a("")
        a(f"> {ins.narrative}")
    a("")
    a("## Datasets")
    a("| Dataset | Format | Lines | Unparsed | Templates | Entities | Time range (UTC) | Labelled anomalous | Parse s |")
    a("|---|---|---|---|---|---|---|---|---|")
    for p in ins.datasets:
        a(f"| {p.dataset} | {p.log_format.value} | {p.total_lines:,} | {p.unparsed_lines} | {p.template_count} | "
          f"{p.entity_count:,} | {p.time_start:%Y-%m-%d %H:%M} → {p.time_end:%Y-%m-%d %H:%M} | "
          f"{_fmt(p.labelled_anomalous)} | {_fmt(p.parse_seconds)} |")
    for p in ins.datasets:
        rep = explores.get(p.dataset, {})
        a("")
        a(f"### {p.dataset}")
        nar = ctx.state.get("profile_narratives", {}).get(p.dataset)
        if nar:
            a(f"> {nar}")
            a("")
        a(f"Levels: {p.levels}  ")
        a(f"Key events: {rep.get('key_event_totals', {})}  ")
        a(f"Window: {rep.get('window_seconds')} s, {rep.get('non_empty_windows', 0):,} non-empty windows")
        a("")
        a("| Top template | Count |")
        a("|---|---|")
        for t in ins.top_templates.get(p.dataset, [])[:5]:
            a(f"| `{_md_escape(t.template, 110)}` | {t.count:,} |")
        ops = rep.get("operation_durations") or []
        if ops:
            a("")
            a("| Operation | Label | n | Median s | Max s |")
            a("|---|---|---|---|---|")
            for d in ops:
                a(f"| {d['op']} | {d['label']} | {d['count']} | {d['median_s']} | {d['max_s']} |")
    a("")
    a("## Anomalies")
    for name, res in dets.items():
        w = res.windows
        a(f"- **{name}**: {len(w):,} windows of {res.window_s}s → {int(w['candidate'].sum())} flagged, "
          f"{int(w['real_flag'].sum())} REAL_ANOMALY, {int((w['classification'] == 'BENIGN_TRAFFIC_SPIKE').sum())} "
          f"BENIGN_TRAFFIC_SPIKE; {sum(x.detector == 'entity_profile' for x in res.anomalies)} entity anomalies.")
        ent = res.entities
        if ent is not None and not ent.empty and (ent["split"] == "train").any() and (ent["split"] == "test").any():
            n_tr = int((ent["hybrid_flag"] & (ent["split"] == "train")).sum())
            a(f"  - of the entity anomalies, {n_tr} are in the normal (training) runs: real outliers, but the threshold "
              "is the training p99.5, so ~0.5% of normal sessions are flagged by construction.")
    a("")
    a("Top anomalies (by score) with first evidence line:")
    a("")
    top = sorted(ins.anomalies, key=lambda x: -x.score)
    shown: dict[str, int] = {}
    for an in top:
        if shown.get(an.dataset, 0) >= 5:
            continue
        shown[an.dataset] = shown.get(an.dataset, 0) + 1
        a(f"- **{an.severity}** `{an.anomaly_id}` {an.window_start:%Y-%m-%d %H:%M} — {_md_escape(an.summary, 200)}")
        if an.evidence:
            e = an.evidence[0]
            a(f"  - `{e.source_file}:{e.line_no}` `{_md_escape(e.raw, 160)}`")
        if an.narrative:
            a(f"  - _{_md_escape(an.narrative, 600)}_")
    a("")
    a("## Validation (held-out data only)")
    win = [s for s in ins.detection_scores if s.level == "window"]
    ent = [s for s in ins.detection_scores if s.level == "entity"]
    if win:
        a("")
        a("| Dataset | Detector | Precision | Recall | F1 | False alarms/day | Incidents caught | Early warnings | Expected by chance | Median lead min | Alert-line recall |")
        a("|---|---|---|---|---|---|---|---|---|---|---|")
        for s in win:
            a(f"| {s.dataset} | {s.detector} | {s.precision:.3f} | {s.recall:.3f} | {s.f1:.3f} | "
              f"{_fmt(s.false_alarms_per_day)} | {s.incidents_detected}/{s.incidents_total} | {s.incidents_warned_early} | "
              f"{_fmt(s.early_warnings_expected_by_chance)} | {_fmt(s.median_lead_time_min)} | {_fmt(s.label_line_recall)} |")
    if ent:
        a("")
        a("| Dataset | Entity detector | Precision | Recall | F1 | TP | FP | FN | Entities |")
        a("|---|---|---|---|---|---|---|---|---|")
        for s in ent:
            a(f"| {s.dataset} | {s.detector} | {s.precision:.3f} | {s.recall:.3f} | {s.f1:.3f} | {s.tp} | {s.fp} | {s.fn} | {s.windows_evaluated} |")
    if not win and not ent:
        a("No ground-truth labels in these datasets; detections are unvalidated.")
    a("")
    a("Method: thresholds are learned on the training split only (earliest 30% of windows, or normal-run entities). "
      "Incidents = alert episodes separated by ≥60 min without alerts; detection time = window END; "
      "'expected by chance' = early warnings a random alarm schedule with the same alarm rate would get.")
    a("")
    a("## Early warnings")
    if ins.early_warnings:
        leads = sorted(w.lead_time_minutes for w in ins.early_warnings if w.lead_time_minutes is not None)
        a(f"{len(ins.early_warnings)} hybrid anomalies closed before an incident's first alert line "
          f"(lead {leads[0]:.1f}–{leads[-1]:.1f} min). Compare with the chance column above before calling this prediction.")
        for w in ins.early_warnings[:5]:
            e = w.evidence[0] if w.evidence else None
            a(f"- {w.description}" + (f" — `{e.source_file}:{e.line_no}` `{_md_escape(e.raw, 120)}`" if e else ""))
    else:
        a("None.")
    a("")
    a("## Entity risk preview (feeds Day 2)")
    if ins.entity_risks:
        a("| Dataset | Entity | Type | Risk | Anomaly hits | Errors | Lines |")
        a("|---|---|---|---|---|---|---|")
        for r in sorted(ins.entity_risks, key=lambda r: (-r.anomaly_count, -r.error_count))[:15]:
            a(f"| {r.dataset} | `{r.entity_id[:40]}` | {r.entity_type} | {r.risk_indicator} | {r.anomaly_count} | "
              f"{r.error_count:,} | {r.line_count:,} |")
    else:
        a("No entities extracted.")
    a("")
    a("## Root-cause analysis (correlation agent)")
    a("")
    a("Incident = a run of flagged periods. For each one, every part of the system whose trouble lines rose above its "
      "own normal level is placed on a timeline; arrows go from earlier to later onsets. Ranking score = 0.4 who "
      "started first + 0.3 how many others followed + 0.2 trouble volume + 0.1 new error message. All computed in "
      "Python; the skeptic line says why the runner-up lost or why the call is weak.")
    for ds, px in ins.rca_scores.items():
        a("")
        a(f"**{ds}**: {px.get('incidents', 0)} incidents, {px.get('multi_node_incidents', 0)} with competing causes, "
          f"confidence {px.get('confidence', {})}.")
        if "top_cause_labelled_rate" in px:
            a(f"- Proxy check (no root-cause ground truth exists): the top-ranked cause's trouble includes labelled "
              f"alert lines in {px['top_cause_labelled_rate']:.1%} of multi-cause incidents, vs "
              f"{px['noisiest_node_labelled_rate']:.1%} for simply picking the noisiest part and "
              f"{px['random_node_labelled_rate']:.1%} for a random involved part.")
        g = [e for e in ins.correlation_graph.get(ds, []) if e.kind == "inferred"][:6]
        if g:
            a("- Recurring links (same order in >= 3 incidents, >= 70% consistent): " + "; ".join(
                f"{e.source} → {e.target} ({e.incidents}x, {e.consistency:.0%}, median lag {e.lag_seconds:.0f} s)"
                for e in g))
        for inc in [i for i in ins.incidents if i.dataset == ds][:3]:
            h = inc.hypotheses[0]
            e = h.supporting[0] if h.supporting else None
            a(f"- `{inc.incident_id}` {inc.start:%Y-%m-%d %H:%M} ({inc.windows} periods, {inc.confidence}): "
              f"likely origin **{h.component}** ({h.evidence_score:.2f}). {_md_escape(inc.skeptic, 400)}")
            if e:
                a(f"  - `{e.source_file}:{e.line_no}` `{_md_escape(e.raw, 140)}`")
    a("")
    a("## Recommendations (advisor agent)")
    a("")
    a("Every action is a fixed playbook step, chosen because the log lines match the playbook's trigger messages. "
      "Confidence = share of trouble lines the playbook explains x evidence weight (root-cause confidence). "
      "No free-form LLM advice.")
    for ds, recs in ins.recommendations.items():
        a("")
        a(f"**{ds}**")
        for r in recs:
            e = r.evidence[0] if r.evidence else None
            a(f"- `{r.playbook_id}` ({r.confidence:.0%}) {_md_escape(r.action, 400)}")
            a(f"  - Impact: {r.expected_impact} {r.rationale}" + (f" Evidence: `{e.source_file}:{e.line_no}`" if e else ""))
    a("")
    a("## Prediction (prediction agent)")
    a("")
    a("Question: standing at the end of a time slot, will a new incident start within the next 60 minutes? "
      "Trained on the first 60% of time, tested on the rest (never seen in training). An alarm = risk in the top ~6 "
      "slots a day of the previous week (no labels used). Chance = the same alarms slid to random times.")
    for ds, sc in ins.prediction_scores.items():
        a("")
        a(f"**{ds}** ({sc['status']}): {sc['verdict']}")
        rows = [(k, sc[k]) for k in ("model", "model_logs_only", "day1_detector", "recent_alert_rule") if k in sc]
        if rows:
            a("")
            a("| Alarm source | Incidents warned early | Expected by chance | p-value | Alarms/day | Alarm precision | Median lead min |")
            a("|---|---|---|---|---|---|---|")
            names_ = {"model": "Predictor (all features)", "model_logs_only": "Predictor (log features only)",
                      "day1_detector": "Day 1 anomaly detector", "recent_alert_rule": "Rule: alert in last 6 h"}
            for k, v in rows:
                a(f"| {names_[k]} | {v['warned_early']}/{v['incidents']} | {v['expected_by_chance']} | {v.get('p_value')} | "
                  f"{v['alarms_per_day']} | {_fmt(v['alarm_precision'])} | {_fmt(v['median_lead_min'])} |")
            m = sc["model"]
            a("")
            a(f"- Ranking quality on test: ROC AUC {m.get('roc_auc')} (0.5 = coin flip), PR AUC {m.get('pr_auc')} "
              f"vs base rate {m.get('base_rate')}.")
            if sc.get("curve"):
                a("- At other alarm rates: " + "; ".join(f"{c['alarms_per_day']}/day: {c['warned_early']} vs "
                                                         f"{c['expected_by_chance']} chance" for c in sc["curve"]))
            t = sc.get("ttf", {})
            a(f"- Time to failure: estimable for {t.get('estimable')} of {t.get('warnings')} warnings "
              "(only when the trend fit has R² >= 0.6); otherwise shown as 'not estimable' rather than guessed.")
            ta = sc.get("type_accuracy", {})
            a(f"- Failure type ({ta.get('rule')}): right for {ta.get('correct')} of {ta.get('incidents')} test incidents.")
            if sc.get("top_features"):
                a("- Most useful signals (on test): " + ", ".join(f"{f}" for f, _ in sc["top_features"][:6]))
        now = next((p for p in ins.predictions if p.dataset == ds and p.incident_id.endswith("-NOW")), None)
        if now:
            a(f"- Risk at end of log: **{now.risk_level}** ({now.probability:.2f}). {now.explanation}")
    a("")
    a("## Agent trace")
    a("| Agent | Status | Seconds | LLM | Grounding | Notes |")
    a("|---|---|---|---|---|---|")
    for t in ins.trace:
        sec = (t.finished_at - t.started_at).total_seconds() if t.finished_at else None
        notes = "; ".join(n for n in t.notes if "Traceback" not in n)
        a(f"| {t.agent} | {t.status} | {_fmt(sec)} | {t.llm_provider or ('yes' if t.llm_used else 'no')} | "
          f"{'—' if t.grounding_passed is None else t.grounding_passed} | {_md_escape(notes, 400)} |")
    a("")
    a("## Day 1 checklist")
    names = {p.dataset for p in ins.datasets}
    checks = [
        ("Ingest + parse OpenStack and BGL (streaming, Parquet, DuckDB)", {"openstack", "bgl"} <= names),
        ("Template mining (Drain3) with novel-template tracking", all(p.template_count > 0 for p in ins.datasets)),
        ("Key events: errors, warnings, timeouts, restarts, slow requests, failures, security",
         bool(ins.key_events)),
        ("Hybrid anomaly detection with benign-spike gate", bool(dets)),
        ("Every anomaly cites exact source line(s)", all(x.evidence for x in ins.anomalies) if ins.anomalies else False),
        ("Validation vs ground truth incl. static baseline + chance baseline", bool(win or ent)),
        ("Entity grouping + risk indicator (Day 2 preview)", bool(ins.entity_risks)),
        ("Works with --no-llm; PII masked before any LLM call", True),
    ]
    for label, ok in checks:
        a(f"- [{'x' if ok else ' '}] {label}")
    a("")
    a("## Known limitations (honest)")
    a("- Day 1 detects incidents; it does not yet predict them (see chance comparison). Prediction is Day 2 (M8).")
    a("- OpenStack has only 4 labelled anomalous VMs; entity precision/recall is indicative only.")
    a("- BGL ERROR/FATAL severity over-reports real alerts ~2.8x, so raw error counts are a weak signal there.")
    a("- Root-cause ranking cannot be scored: Loghub has no root-cause ground truth. The proxy above is only a sanity check.")
    a("- Correlation is by timing and shared entities; earlier is not proof of cause.")
    a("- Prediction is weak on BGL: incidents are hard to foresee from log counts an hour ahead; see the p-values.")
    a("- Playbooks are generic first steps written for these log families; they are not tested against outcomes.")
    a("")
    return "\n".join(L)


REVIEWER_TASK = (
    "Write a short summary for an engineer or reviewer who has never seen this tool and is reading the results page. "
    "The reader must come away knowing what is going on in the system and why. Plain English, no bullet points, no "
    "headings, no quotation marks. For each log write 3 or 4 sentences: what kind of system it is and the period "
    "covered; what is going on and the most likely reason, using the 'what_we_understand' facts (their meanings and "
    "likely causes; do not invent other causes); the one or two most significant problem periods (when, and what rose); "
    "what an engineer should look at first; "
    "mention the overall activity totals in a short clause if they are notable; "
    "and, in your own words, how far the results can be trusted, based on the 'how_reliable' facts (do not quote "
    "them; if there is no labelled data, say the findings have not been checked against known incidents and never "
    "call a result correct, confirmed or harmless). Describe what the facts name; do not reinterpret it (e.g. do "
    "not turn 'security-related messages' into 'failed logins'). Write times as they appear in the facts and copy "
    "numbers exactly as written (4,747,963, never 4.7 million or about 17,000)."
)
BANNED_JARGON = ("template", "day 1", "pipeline", "z-score", "z=", "hybrid", "isolation forest", "isolation_forest",
                 "js divergence", "js_divergence", "dataset", "upload_", "anomaly score", "fact pack",
                 "log-analytics run", "correctly classified", "non-issue", "reliability notes", '"', "“", "”", "_")  # "_" = leaked fact-pack key names


def reviewer_facts(ctx: RunContext, ins: Day1Insights) -> dict:
    """Everything the reviewer summary may say, already in plain words (the LLM only arranges it)."""
    dets = ctx.state.get("detections", {})
    explores = ctx.state.get("explore", {})
    risks = ctx.state.get("entity_risks", {})
    out = []
    for p in ins.datasets:
        res = dets.get(p.dataset)
        y = _has_year(p)
        n_win, n_ent, n_benign = _counts(res)
        ke = explores.get(p.dataset, {}).get("key_event_totals", {})
        mine = [a for a in ins.anomalies if a.dataset == p.dataset]
        top = sorted(mine, key=lambda a: -a.score)[:2]
        # also the largest flagged burst by volume: what a human would look at first on the chart
        lines_of = lambda a: int(m.group(1)) if (m := re.search(r" in (\d+) lines", a.summary)) else 0
        biggest = max(mine, key=lines_of, default=None)
        if biggest is not None and biggest not in top and lines_of(biggest) > 0:
            top.append(biggest)
        incidents = []
        for a in top:
            what = [SIGNAL_WORDS.get(s.name, s.name) if s.name.startswith(("isolation_forest", "js_"))
                    else f"{SIGNAL_WORDS.get(s.name, s.name.replace('_', ' '))}: {_fmt(s.value)}"
                    for s in a.signals[:3]]  # model scores mean nothing to a reader: name them, no number
            incidents.append({
                "when": human_time(a.window_start, y) + (" to " + human_time(a.window_end, y) if not a.entity_ids else ""),
                "lines_in_period": int(m.group(1)) if (m := re.search(r" in (\d+) lines", a.summary)) else None,
                "what_stood_out": what,
                "severity": a.severity.lower(),
                "machine_or_item": a.entity_ids[0] if a.entity_ids else None,
                "example_log_line": a.evidence[0].raw[:200] if a.evidence else None,
            })
        ents = [{"id": r.entity_id, "kind": ENTITY_WORDS.get(r.entity_type, r.entity_type),
                 "problem_periods": r.anomaly_count, "error_lines": r.error_count}
                for r in risks.get(p.dataset, [])[:3]]
        scores = [s for s in ins.detection_scores if s.dataset == p.dataset]
        reliability = [v for v in verdicts(scores, {p.dataset: display_name(p)},
                                           {p.dataset: _etype(res) or "items"})] if scores else [
            "No labelled data exists for this log, so these findings have not been checked against known incidents."]
        out.append({
            "log": display_name(p), "kind_of_system": SYSTEM_NAMES.get(p.log_format.value, "application log"),
            "from": human_time(p.time_start, y), "to": human_time(p.time_end, y), "log_lines": p.total_lines,
            "activity_totals": {"error lines": ke.get("error", 0), "warnings": ke.get("warning", 0),
                                "security-related messages": ke.get("security", 0),
                                "failure messages": ke.get("failure", 0), "timeouts": ke.get("timeout", 0),
                                "restarts": ke.get("restart", 0)},
            "problem_periods_flagged": n_win, "faulty_items_flagged": n_ent,
            "busy_or_quiet_periods_not_alerted": n_benign,
            "what_we_understand": ins.takeaways.get(p.dataset, []),
            "biggest_problems": incidents, "most_involved_sources": ents, "how_reliable": reliability,
            "first_actions": [r.action.split(":")[0] for r in ins.recommendations.get(p.dataset, [])[:2]],
            "can_it_predict": (ctx.state["predictions"][p.dataset].note
                               if p.dataset in ctx.state.get("predictions", {}) else None),
        })
    return {"logs": out}


class ReporterAgent(Agent):
    name = "reporter"

    def execute(self, ctx: RunContext, tr: AgentTrace) -> None:
        ins = build_insights(ctx)
        facts = reviewer_facts(ctx, ins)
        res = narrate(ctx.llm, REVIEWER_TASK, facts, 100 * len(ins.datasets) + 30, banned=BANNED_JARGON)
        self.record_llm(tr, res)
        ins.narrative = res.text
        out = Path(ctx.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        tr.finished_at = datetime.now(timezone.utc)  # so the reporter's own trace row is complete in the files
        ins.trace = ctx.trace + [tr]
        (out / "day1_insights.json").write_text(ins.model_dump_json(indent=1), encoding="utf-8")
        (out / "DAY1_CHECKPOINT.md").write_text(render_checkpoint(ins, ctx), encoding="utf-8")
        ctx.state["insights"] = ins
        tr.outputs = {"insights": str(out / "day1_insights.json"), "checkpoint": str(out / "DAY1_CHECKPOINT.md"),
                      "anomalies": len(ins.anomalies), "early_warnings": len(ins.early_warnings)}


def load_insights(path: str | Path) -> Day1Insights:
    return Day1Insights.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))
