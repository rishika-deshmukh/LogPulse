"""Agent 5 core: playbook-bound recommendations and a read-only, grounded question answerer.

Recommendations never come from free LLM text: every action is a fixed playbook step, picked because the incident's
own log lines match the playbook's trigger messages (knowledge-base keys from explain.py). Confidence is computed:
  confidence = coverage (share of the incident's trouble lines the playbook explains)
             x evidence weight (root-cause confidence: strong 1.0 / moderate 0.8 / weak 0.6, dataset-level 0.7)
clipped to [0.05, 0.95]. Expected impact quotes how many trouble lines the action addresses.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .explain import breakdown, match
from .models import Evidence, IncidentCorrelation, Recommendation


@dataclass(frozen=True)
class Playbook:
    id: str
    title: str
    triggers: tuple[str, ...]   # knowledge-base keys from explain.KB
    steps: tuple[str, ...]
    impact: str


PLAYBOOKS: list[Playbook] = [
    Playbook("PB-HW-MEM", "Isolate and replace failing memory/CPU hardware",
             ("bgl_parity", "bgl_ecc", "bgl_tlb", "bgl_kernel_term"),
             ("List the nodes with repeated cache/memory errors in the cited lines.",
              "Drain jobs from those nodes and mark them out of service.",
              "Run hardware diagnostics; replace the node card if errors repeat.",
              "Re-run affected jobs from their last checkpoint."),
             "Removes repeat crashes from the same faulty nodes."),
    Playbook("PB-HW-ENV", "Check cooling, power and node cards",
             ("bgl_temp", "bgl_nodecard", "bgl_torus"),
             ("Check rack temperature, fans and power supplies for the named location.",
              "Check the node/link card status in the control system.",
              "Schedule a service action if a card is degraded."),
             "Prevents heat- or power-induced hardware failures from spreading."),
    Playbook("PB-JOB-IO", "Recover jobs that lost their I/O link",
             ("bgl_ciod_link", "bgl_ciod_other", "bgl_lustre"),
             ("Find the node/I-O node that failed just before the link dropped (see root-cause panel).",
              "Restart the I/O node or remove the failed compute node from the partition.",
              "Resubmit the affected jobs."),
             "Restores running jobs; the link errors themselves are a symptom."),
    Playbook("PB-JOB-CFG", "Fix job configuration errors (not a machine fault)",
             ("bgl_job_path",),
             ("Tell the job owner which program/path is missing (cited line).",
              "Add a pre-submit check for missing executables and folders.",
              "Filter these lines out of hardware alerting."),
             "Cuts noise: these errors are user mistakes, not system failures."),
    Playbook("PB-MAINT", "Confirm planned maintenance before escalating",
             ("bgl_service", "bgl_idoproxy", "gen_restart"),
             ("Check the maintenance calendar for this time and location.",
              "If planned, annotate the incident and suppress related alerts.",
              "If not planned, treat the restarts as a crash and read the lines before them."),
             "Avoids paging on-call for planned work."),
    Playbook("PB-OS-PERIODIC", "Stabilise nova periodic/image-cache tasks",
             ("os_image_cache", "os_periodic"),
             ("Read the first traceback line of the failing periodic task.",
              "Check the image cache directory for missing or locked files.",
              "Upgrade/patch nova-compute if it is a known bug; restart nova-compute if the task is stuck."),
             "Stops recurring background errors; running VMs are usually unaffected."),
    Playbook("PB-OS-CAPACITY", "Add or free compute capacity",
             ("os_no_host", "os_spawn_time", "spark_oom", "spark_lost_exec", "gen_disk"),
             ("Check free CPU/RAM/disk on the hosts involved.",
              "Move or stop low-priority workloads, or add capacity.",
              "Raise memory limits for jobs killed for memory."),
             "Reduces slow start-ups and killed workloads."),
    Playbook("PB-NET", "Check the network path between services",
             ("os_vif", "gen_conn", "gen_timeout", "hdfs_serving", "spark_fetch", "bgl_torus"),
             ("Check that the target service is up (health endpoint, process list).",
              "Check network errors/drops on the hosts involved.",
              "Retry with back-off; fail over if the target stays down."),
             "Restores service-to-service calls; timeouts are often the first symptom."),
    Playbook("PB-SEC-BRUTE", "Block password-guessing attacks",
             ("ssh_failed_pw", "ssh_invalid_user", "ssh_auth_fail", "ssh_breakin", "ssh_max_auth", "ssh_no_ident"),
             ("Block the top source addresses at the firewall (see 'most involved sources').",
              "Install fail2ban (or equivalent) to auto-block repeated failures.",
              "Disable SSH password login; allow keys only; disable root login.",
              "Check whether any attacking address also has a successful login."),
             "Stops the attack traffic and removes the risk of a guessed password."),
    Playbook("PB-STORAGE", "Check data-node disks and block replication",
             ("hdfs_recv", "hdfs_missing", "gen_disk"),
             ("Check disk health and free space on the data node.",
              "Run a file-system check and re-replicate under-replicated blocks."),
             "Prevents data loss from failing disks."),
    Playbook("PB-SW-BUG", "Triage the software exception",
             ("gen_exception", "gen_crash", "gen_fail", "os_not_found"),
             ("Group the exceptions by type and first stack-trace line.",
              "Check the release/change log around the first occurrence.",
              "Roll back or hot-fix if it started after a change."),
             "Removes the error at its source instead of retrying around it."),
]
_BY_KEY: dict[str, list[Playbook]] = {}
for _pb in PLAYBOOKS:
    for _k in _pb.triggers:
        _BY_KEY.setdefault(_k, []).append(_pb)

CONF_WEIGHT = {"strong": 1.0, "moderate": 0.8, "weak": 0.6}
MIN_LINES = {"log": 20, "incident": 5}  # below this there is too little evidence to recommend anything


def _recommend(df: pd.DataFrame, weight: float, context: str, top: int = 3, total: int | None = None
               ) -> list[Recommendation]:
    """Map trouble messages (template rows with counts) to playbooks and score them.
    `total` = all trouble lines in scope (defaults to the rows given)."""
    if df is None or df.empty:
        return []
    total = int(total if total is not None else df["n"].sum())
    hits: dict[str, dict] = {}
    for r in df.itertuples(index=False):
        k = match(r.template or r.raw)
        if not k or k.category == "normal":
            continue  # routine messages (housekeeping, lifecycle) never trigger an action
        for pb in _BY_KEY.get(k.key, []):
            h = hits.setdefault(pb.id, {"pb": pb, "n": 0, "msgs": [], "ev": None})
            h["n"] += int(r.n)
            h["msgs"].append(k.title.lower())
            if h["ev"] is None:
                h["ev"] = Evidence(source_file=r.source_file, line_no=int(r.line_no), raw=r.raw)
    out = []
    for h in sorted(hits.values(), key=lambda h: -h["n"])[:top]:
        cov = h["n"] / total if total else 0.0
        if cov < 0.01:
            continue  # explains under 1% of the trouble: not worth an action
        conf = round(min(max(cov * weight, 0.05), 0.95), 2)
        pb = h["pb"]
        msgs = ", ".join(dict.fromkeys(h["msgs"]))
        out.append(Recommendation(
            action=f"{pb.title}: " + " ".join(f"{i}. {s}" for i, s in enumerate(pb.steps, 1)),
            playbook_id=pb.id, confidence=conf,
            expected_impact=f"{pb.impact} Addresses {h['n']:,} of {total:,} trouble lines {context} ({cov:.0%}).",
            rationale=f"Matched because the lines show: {msgs}. Confidence = {cov:.0%} of lines covered x "
                      f"{weight} evidence weight.",
            evidence=[h["ev"]] if h["ev"] else []))
    return out


def advise_incident(ds_dir: str | Path, inc: IncidentCorrelation) -> list[Recommendation]:
    s, e = inc.start.timestamp(), inc.end.timestamp()
    df = breakdown(ds_dir, s, e, top=12)
    if df.empty or int(df["n"].sum()) < MIN_LINES["incident"]:
        return []
    total = sum(h.trouble_lines for h in inc.hypotheses) or None
    return _recommend(df, CONF_WEIGHT[inc.confidence], "in this incident",
                      total=max(total, int(df["n"].sum())) if total and not df.empty else None)


def advise_dataset(ds_dir: str | Path) -> list[Recommendation]:
    from .correlator import _TROUBLE_SQL
    from .storage import connect
    con = connect(ds_dir)
    try:
        df = con.execute(f"""SELECT template_id, any_value(template) AS template, min_by(raw, line_no) AS raw,
                                    min(line_no) AS line_no, min_by(source_file, line_no) AS source_file, count(*) AS n
                             FROM records WHERE {_TROUBLE_SQL} GROUP BY 1 ORDER BY n DESC LIMIT 25""").df()
        total = con.execute(f"SELECT count(*) FROM records WHERE {_TROUBLE_SQL}").fetchone()[0]
    finally:
        con.close()
    if total < MIN_LINES["log"]:
        return []
    return _recommend(df, 0.7, "in the whole log", top=4, total=total)


# --------------------------------------------------------------------------- read-only Q&A
INTENTS = [
    ("prediction", r"predict|forecast|future|next|will .*(fail|break|happen)|risk|early warning|ttf|time to failure"),
    ("root_cause", r"root|cause|why|origin|started|trigger|responsible|blame"),
    ("advice", r"what (should|do|can) (i|we)|fix|recommend|action|playbook|resolve|mitigate|prevent|how to"),
    ("accuracy", r"accura|precision|recall|f1|trust|reliab|validat|false alarm|good is"),
    ("sources", r"which (node|ip|vm|host|machine|source|address|instance)|top (node|ip|source|vm)|attacker|most involved"),
    ("timeline", r"when|what happened|time|date|period|peak|worst|biggest"),
    ("overview", r"summar|overview|what is (this|going on)|understand|explain|tell me"),
]
_ID = re.compile(r"\b(?:\d{1,3}(?:\.\d{1,3}){3}|R\d\d-M\d-[A-Z0-9:\-]+|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|req-[0-9a-f\-]{36})\b", re.I)
_QUOTED = re.compile(r"[\"']([^\"']{3,60})[\"']")
_MON = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
_DATE_ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_DATE_DM = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b", re.I)
_DATE_MD = re.compile(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+(\d{1,2})(?:st|nd|rd|th)?\b", re.I)


def find_date(question: str) -> tuple[int | None, int, int] | None:
    """(year or None, month, day) mentioned in the question."""
    if m := _DATE_ISO.search(question):
        return int(m.group(1)), int(m.group(2)), int(m.group(3))
    if m := _DATE_DM.search(question):
        return None, _MON[m.group(2).lower()[:3]], int(m.group(1))
    if m := _DATE_MD.search(question):
        return None, _MON[m.group(1).lower()[:3]], int(m.group(2))
    return None


def route(question: str) -> list[str]:
    q = question.lower()
    tools = [name for name, rx in INTENTS if re.search(rx, q)]
    if _ID.search(question):
        tools.insert(0, "entity")
    if find_date(question):
        tools = ["date"] + [t for t in tools if t not in ("timeline", "root_cause")]
    if _QUOTED.search(question) or re.search(r"\b(search|grep|find|lines? (with|containing|mentioning))\b", q):
        tools.insert(0, "search")
    return list(dict.fromkeys(tools)) or ["overview"]


def gather(question: str, ins: dict, dataset: str, ds_dir: Path) -> dict:
    """Run the routed read-only tools; return compact facts + cited lines. Nothing here writes anything."""
    from .storage import connect
    tools = route(question)
    facts: dict = {"question": question, "log": dataset}
    cites: list[dict] = []
    tk = ins.get("takeaways", {}).get(dataset, [])
    for t in tools:
        if t == "overview":
            facts["what_we_understand"] = tk[:5]
        elif t == "accuracy":
            facts["how_reliable"] = [l for l in ins.get("summary", "").split("\n") if dataset.lower() in l.lower()
                                     or l.lower().startswith(_disp(ins, dataset).lower())][:4]
        elif t == "date":
            y, mo, d = find_date(question)
            def on_day(iso: str) -> bool:
                return int(iso[5:7]) == mo and int(iso[8:10]) == d and (y is None or int(iso[:4]) == y)
            an = sorted([a for a in ins.get("anomalies", []) if a["dataset"] == dataset and on_day(a["window_start"])],
                        key=lambda a: -a["score"])
            incs = [i for i in ins.get("incidents", []) if i["dataset"] == dataset and on_day(i["start"])]
            facts["that_day"] = {"problem_periods_flagged": len(an), "incidents_with_root_cause_analysis": len(incs)}
            if an:
                from .explain import explain_anomaly
                ex = explain_anomaly(ds_dir, an[0])
                facts["that_day"]["worst_period"] = {"when": ex["where"], "what": ex["headline"],
                                                     "likely_cause": ex["likely_cause"], "check_first": ex["what_to_check"],
                                                     "what_stood_out": ex.get("stood_out", [])}
                cites += [m["example"] for m in ex["messages"][:2]]
            for i in incs[:2]:
                facts["that_day"].setdefault("root_cause", []).append(
                    {"likely_origin": i["hypotheses"][0]["component"], "confidence": i["confidence"], "skeptic": i["skeptic"]})
            if an and not incs:
                facts["that_day"]["root_cause_note"] = ("This day is not among the 30 incidents kept with a full "
                                                        "root-cause ranking; the likely cause above comes from what "
                                                        "the messages usually mean.")
            if not an and not incs:
                facts["that_day"]["note"] = "No problem was flagged on that day in this log."
        elif t == "prediction":
            sc = ins.get("prediction_scores", {}).get(dataset, {})
            now = next((p for p in ins.get("predictions", []) if p["dataset"] == dataset and p["incident_id"].endswith("-NOW")), None)
            m_ = sc.get("model") or {}
            facts["prediction"] = {"verdict": sc.get("verdict"),
                                   "test_incidents": m_.get("incidents"), "incidents_warned_before": m_.get("warned_early"),
                                   "random_alarms_would_warn_before": m_.get("expected_by_chance"),
                                   "predictor_alarms_per_day": m_.get("alarms_per_day"), "p_value": m_.get("p_value"),
                                   "risk_now": now and {k: now[k] for k in ("risk_level", "probability", "estimated_ttf_minutes",
                                                                            "predicted_failure_type")}}
        elif t == "root_cause":
            incs = [i for i in ins.get("incidents", []) if i["dataset"] == dataset][:3]
            facts["incidents"] = [{"start": i["start"][:16].replace("T", " "), "likely_origin": i["hypotheses"][0]["component"],
                                   "confidence": i["confidence"], "skeptic": i["skeptic"]} for i in incs]
            for i in incs[:2]:
                e = i["hypotheses"][0]["supporting"][0]
                cites.append(e)
            rec = [e for e in ins.get("correlation_graph", {}).get(dataset, []) if e["kind"] == "inferred"][:3]
            if rec:
                facts["recurring_patterns"] = [f"{e['source']} then {e['target']} ({e['incidents']} incidents)" for e in rec]
        elif t == "advice":
            recs = ins.get("recommendations", {}).get(dataset, [])[:3]
            facts["recommended_actions"] = [{"action": r["action"], "confidence": r["confidence"],
                                             "expected_impact": r["expected_impact"]} for r in recs]
            cites += [r["evidence"][0] for r in recs if r["evidence"]]
        elif t == "sources":
            facts["most_involved"] = [{"id": r["entity_id"], "kind": r["entity_type"], "problem_periods": r["anomaly_count"],
                                       "error_lines": r["error_count"]}
                                      for r in ins.get("entity_risks", []) if r["dataset"] == dataset][:5]
        elif t == "timeline":
            an = sorted([a for a in ins.get("anomalies", []) if a["dataset"] == dataset], key=lambda a: -a["score"])[:3]
            facts["biggest_problem_periods"] = [{"when": a["window_start"][:16].replace("T", " "), "severity": a["severity"],
                                                 "summary": a["summary"][:160]} for a in an]
            cites += [a["evidence"][0] for a in an if a["evidence"]][:2]
        elif t == "entity":
            ent = _ID.search(question).group(0)
            con = connect(ds_dir)
            try:
                n, first, last = con.execute("SELECT count(*), min(ts), max(ts) FROM records WHERE entity_id = ? OR "
                                             "host = ?", [ent, ent]).fetchone()
                rows = con.execute("SELECT source_file, line_no, raw FROM records WHERE entity_id = ? OR host = ? "
                                   "ORDER BY line_no LIMIT 3", [ent, ent]).df()
            finally:
                con.close()
            facts["item"] = {"id": ent, "lines": int(n), "first_seen": str(first)[:16], "last_seen": str(last)[:16]}
            cites += rows.to_dict("records")
        elif t == "search":
            m = _QUOTED.search(question)
            term = m.group(1) if m else re.sub(r".*\b(?:search|grep|find|containing|mentioning|with)\b\s*", "", question).strip(" ?.")[:60]
            con = connect(ds_dir)
            try:
                n = con.execute("SELECT count(*) FROM records WHERE contains(lower(raw), lower(?))", [term]).fetchone()[0]
                rows = con.execute("SELECT source_file, line_no, raw FROM records WHERE contains(lower(raw), lower(?)) "
                                   "ORDER BY line_no LIMIT 3", [term]).df()
            finally:
                con.close()
            facts["search"] = {"text": term, "matching_lines": int(n)}
            cites += rows.to_dict("records")
    seen, uniq = set(), []
    for c in cites:
        k = (c["source_file"], int(c["line_no"]))
        if k not in seen:
            seen.add(k)
            uniq.append({"source_file": c["source_file"], "line_no": int(c["line_no"]), "raw": c["raw"]})
    return {"tools": tools, "facts": facts, "evidence": uniq[:5]}


def _disp(ins: dict, dataset: str) -> str:
    for p in ins.get("datasets", []):
        if p["dataset"] == dataset:
            from .reporter import display_name
            return display_name(p["source_files"][0] if dataset.startswith("upload_") and p["source_files"] else dataset)
    return dataset


ANSWER_TASK = ("Answer the engineer's question in plain English using only the facts. 2 to 5 sentences. If the facts "
               "do not answer the question, say what is known and what is not. Copy numbers, names and times exactly. "
               "No quotation marks.")


def fallback_answer(g: dict) -> str:
    """Deterministic answer when no LLM is available: the facts, rendered as sentences."""
    f, out = g["facts"], []
    for t in f.get("what_we_understand", [])[:3]:
        out.append(t)
    if "prediction" in f and f["prediction"]["verdict"]:
        out.append(f["prediction"]["verdict"])
        rn = f["prediction"].get("risk_now")
        if rn:
            out.append(f"Risk at the end of the log: {rn['risk_level']}.")
    for i in f.get("incidents", [])[:2]:
        out.append(f"Incident at {i['start']}: likely origin {i['likely_origin']} ({i['confidence']}). {i['skeptic']}")
    for r in f.get("recommended_actions", [])[:2]:
        out.append(f"Recommended ({r['confidence']:.0%} confidence): {r['action']}")
    for s in f.get("most_involved", [])[:3]:
        out.append(f"{s['id']} ({s['kind']}): {s['problem_periods']} problem periods, {s['error_lines']:,} error lines.")
    for p in f.get("biggest_problem_periods", [])[:2]:
        out.append(f"{p['when']} UTC ({p['severity']}): {p['summary']}")
    if "that_day" in f:
        td = f["that_day"]
        out.append(td.get("note") or f"{td['problem_periods_flagged']} problem periods were flagged that day.")
        if "worst_period" in td:
            w = td["worst_period"]
            out.append(f"Worst: {w['when']}. {w['what']}" + (f" Likely cause: {w['likely_cause']}" if w["likely_cause"] else "")
                       + (f" Check first: {w['check_first']}" if w["check_first"] else ""))
        for rc in td.get("root_cause", [])[:1]:
            out.append(f"Likely origin: {rc['likely_origin']} ({rc['confidence']}).")
    if "item" in f:
        it = f["item"]
        out.append(f"{it['id']} appears in {it['lines']:,} lines, from {it['first_seen']} to {it['last_seen']}.")
    if "search" in f:
        out.append(f"{f['search']['matching_lines']:,} lines contain '{f['search']['text']}'.")
    for h in f.get("how_reliable", [])[:2]:
        out.append(h)
    return " ".join(out) or "No facts in this report answer that question."
