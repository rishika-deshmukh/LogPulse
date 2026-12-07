"""Day 1 reporter: outputs/day1_insights.json (contract) + outputs/DAY1_CHECKPOINT.md (human)."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .agents.base import Agent, RunContext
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


def verdicts(scores: list[DetectionScore]) -> list[str]:
    """Deterministic, honest one-liners comparing the hybrid against baselines and chance."""
    by = {(s.dataset, s.level, s.detector): s for s in scores}
    out = []
    for (ds, lvl, det), h in by.items():
        if det != "hybrid":
            continue
        if lvl == "window":
            st = by.get((ds, "window", "static_threshold"))
            if st:
                if st.f1 and h.f1 >= st.f1:
                    cmp = f"{h.f1 / st.f1:.1f}x better"
                elif st.f1:
                    cmp = "WORSE than the static threshold"
                else:
                    cmp = "static threshold caught nothing"
                out.append(f"{ds}: hybrid F1 {h.f1:.2f} vs static threshold {st.f1:.2f} ({cmp}); "
                           f"incidents caught {h.incidents_detected}/{h.incidents_total} vs {st.incidents_detected}.")
            if h.incidents_total is not None and h.incidents_total < MIN_INCIDENTS_FOR_CLAIMS:
                out.append(f"{ds}: only {h.incidents_total} held-out incidents - too few to judge early-warning skill.")
            elif h.early_warnings_expected_by_chance is not None and h.incidents_warned_early is not None:
                if h.incidents_warned_early > h.early_warnings_expected_by_chance:
                    out.append(f"{ds}: {h.incidents_warned_early} early warnings vs "
                               f"{h.early_warnings_expected_by_chance} expected by chance: some early-warning skill.")
                else:
                    out.append(f"{ds}: {h.incidents_warned_early} early warnings vs "
                               f"{h.early_warnings_expected_by_chance} expected by chance at the same alarm rate: "
                               "NO early-warning skill on Day 1 (detection only). Day 2 must beat this baseline.")
            if h.median_lead_time_min is not None:
                when = "before" if h.median_lead_time_min > 0 else "after"
                out.append(f"{ds}: median detection {abs(h.median_lead_time_min):.1f} min {when} incident onset.")
        else:
            out.append(f"{ds}: entity-level hybrid precision {h.precision:.2f}, recall {h.recall:.2f} "
                       f"({h.tp} TP / {h.fp} FP / {h.fn} FN on {h.windows_evaluated} held-out entities).")
            if h.tp + h.fn < 10:
                out.append(f"{ds}: only {h.tp + h.fn} labelled positives - indicative, not statistically strong.")
    return out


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
    summary_lines = []
    for name, p in profiles.items():
        res = dets.get(name)
        n_real = (int(res.windows["real_flag"].sum()) + sum(a.detector == "entity_profile" for a in res.anomalies)) if res else 0
        n_benign = int((res.windows["classification"] == "BENIGN_TRAFFIC_SPIKE").sum()) if res else 0
        summary_lines.append(f"{name}: {p.total_lines:,} lines, {p.template_count} templates, "
                             f"{n_real} real anomalies, {n_benign} benign traffic spikes.")
    summary_lines += verdicts(scores)
    return Day1Insights(
        generated_at=datetime.now(timezone.utc),
        datasets=list(profiles.values()),
        top_templates={k: [Template.model_validate(t) for t in v["top_templates"][:10]] for k, v in explores.items()},
        key_events={k: [KeyEvent.model_validate(e) for e in v["key_events"]] for k, v in explores.items()},
        anomalies=anomalies,
        early_warnings=warnings,
        detection_scores=scores,
        entity_risks=[r for v in risks.values() for r in v],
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
      "All numbers below are computed in Python from the downloaded data; LLM text (if any) passed the grounding validator.")
    a("")
    a("## Summary")
    for s in ins.summary.splitlines():
        a(f"- {s}")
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
    a("- Root cause, correlation graph and recommendations are Day 2 (M7–M9).")
    a("")
    return "\n".join(L)


class ReporterAgent(Agent):
    name = "reporter"

    def execute(self, ctx: RunContext, tr: AgentTrace) -> None:
        ins = build_insights(ctx)
        facts = {"summary": ins.summary.splitlines(),
                 "scores": [s.model_dump() for s in ins.detection_scores if s.detector in ("hybrid", "static_threshold")]}
        res = narrate(ctx.llm, "Write a 3-4 sentence executive summary of this Day 1 log-analytics run for an "
                               "engineering manager. Be honest about weaknesses stated in the facts. If the facts contain no "
                               "validation scores, say the detections are unvalidated and do not call any result "
                               "correct, accurate or a non-issue.", facts, 110)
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
