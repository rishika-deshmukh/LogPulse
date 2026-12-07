"""Agent 2 - Anomaly Detector: hybrid detectors, spike gate, validation, entity risk preview."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..anomaly import DetectionResult, _epoch, _utc, detect, save
from ..evaluate import evaluate
from ..llm import narrate
from ..models import AgentTrace, Anomaly, EntityRisk
from ..storage import connect
from .base import Agent, RunContext

RISK_ENTITY_TYPES = ("instance", "block", "node", "ip", "app")


def entity_risks(ds_dir: Path, res: DetectionResult, top: int = 25) -> list[EntityRisk]:
    """Day 1 preview for Day 2: which entities show up most in confirmed anomalies.

    anomaly_count = real anomaly windows in which the entity logged a WARN/ERROR/FATAL line,
    plus 1 if the entity-session detector flagged it. Risk tiers are relative cut-offs among entities
    with anomaly_count > 0 (>= p90 HIGH, >= p60 MEDIUM). They are a ranking, not probabilities.
    """
    con = connect(ds_dir)
    try:
        types = [r[0] for r in con.execute(
            "SELECT DISTINCT entity_type FROM records WHERE entity_type IS NOT NULL").fetchall()]
        etype = next((t for t in RISK_ENTITY_TYPES if t in types), None)
        if etype is None:
            return []
        real = res.windows.loc[res.windows["real_flag"], ["window_start"]]
        con.register("real_w", pd.DataFrame({"w": _epoch(real["window_start"]).astype(float)}))
        df = con.execute(f"""
            WITH e AS (SELECT entity_id, service, ts, ts_epoch, level,
                              floor(ts_epoch / {res.window_s}) * {res.window_s} AS w
                       FROM records WHERE entity_type = '{etype}'),
            hits AS (SELECT entity_id, count(DISTINCT e.w) AS win_hits FROM e JOIN real_w r ON e.w = r.w
                     WHERE level IN ('WARN','ERROR','FATAL') GROUP BY 1)
            SELECT e.entity_id, count(*) AS line_count,
                   sum((level IN ('ERROR','FATAL'))::INT) AS error_count,
                   list(DISTINCT service) FILTER (WHERE service IS NOT NULL) AS services,
                   min(ts) AS first_ts, max(ts) AS last_ts,
                   coalesce(any_value(h.win_hits), 0) AS win_hits
            FROM e LEFT JOIN hits h USING (entity_id) GROUP BY 1""").df()
    finally:
        con.close()
    flagged = set()
    if res.entities is not None and not res.entities.empty:
        flagged = set(res.entities.loc[res.entities["hybrid_flag"], "entity_id"])
    df["anomaly_count"] = df["win_hits"].astype(int) + df["entity_id"].isin(flagged).astype(int)
    df = df.sort_values(["anomaly_count", "error_count", "entity_id"], ascending=[False, False, True])
    pos = df.loc[df["anomaly_count"] > 0, "anomaly_count"]
    tiers = {}
    if len(pos):
        # value cut-offs, not ranks, so entities with equal evidence always get the same tier
        q90, q60 = float(pos.quantile(0.9)), float(pos.quantile(0.6))
        for eid, c in zip(df["entity_id"], df["anomaly_count"]):
            if c > 0:
                tiers[eid] = "HIGH" if c >= q90 else "MEDIUM" if c >= q60 else "LOW"
    for eid in flagged:  # the session detector's own verdict always counts as high risk
        tiers[eid] = "HIGH"
    out = []
    for r in df.head(top).itertuples(index=False):
        out.append(EntityRisk(
            entity_id=r.entity_id, entity_type=etype, dataset=res.dataset, line_count=int(r.line_count),
            error_count=int(r.error_count), anomaly_count=int(r.anomaly_count),
            services=sorted(r.services) if isinstance(r.services, (list, np.ndarray)) else [],
            first_ts=_utc(r.first_ts), last_ts=_utc(r.last_ts), risk_indicator=tiers.get(r.entity_id, "LOW")))
    return out


def anomaly_facts(a: Anomaly) -> dict:
    return {
        "anomaly_id": a.anomaly_id, "classification": a.classification, "severity": a.severity,
        "score": a.score, "window_start": str(a.window_start), "window_end": str(a.window_end),
        "services": a.services, "entities": a.entity_ids, "summary": a.summary,
        "signals": [s.model_dump() for s in a.signals],
        "evidence": [{"source_file": e.source_file, "line_no": e.line_no, "raw": e.raw[:300]} for e in a.evidence],
    }


class AnomalyAgent(Agent):
    name = "anomaly_detector"

    def __init__(self, narrate_top: int = 3):
        self.narrate_top = narrate_top

    def execute(self, ctx: RunContext, tr: AgentTrace) -> None:
        results, evals, risks = {}, {}, {}
        for name in ctx.datasets:
            ds = ctx.ds_dirs[name]
            res = detect(ds)
            save(res, ds)
            ev = evaluate(ds, res)
            results[name], evals[name] = res, ev
            risks[name] = entity_risks(ds, res)
            real = sorted([a for a in res.anomalies if a.classification == "REAL_ANOMALY"], key=lambda a: -a.score)
            for a in real[: self.narrate_top]:
                r = narrate(ctx.llm, "Explain this detected anomaly to an on-call engineer: what was abnormal, how "
                                     "strong the signal is versus baseline, and what the cited log lines show. Do not "
                                     "speculate about root cause beyond the evidence.", anomaly_facts(a), 110)
                self.record_llm(tr, r)
                if r.text:
                    a.narrative = r.text
            w = res.windows
            tr.notes.append(f"{name}: {len(w):,} windows of {res.window_s}s, {int(w['real_flag'].sum())} real anomalies, "
                            f"{int((w['classification'] == 'BENIGN_TRAFFIC_SPIKE').sum())} benign spikes, "
                            f"{sum(a.detector == 'entity_profile' for a in res.anomalies)} entity anomalies")
        ctx.state["detections"] = results
        ctx.state["evaluations"] = evals
        ctx.state["entity_risks"] = risks
        tr.outputs = {
            name: {"real_anomalies": int(r.windows["real_flag"].sum()) +
                   sum(a.detector == "entity_profile" for a in r.anomalies),
                   "scores": [s.model_dump() for s in evals[name]["window_scores"] + evals[name]["entity_scores"]
                              if s.detector == "hybrid"]}
            for name, r in results.items()}
