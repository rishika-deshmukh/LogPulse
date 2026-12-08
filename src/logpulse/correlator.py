"""Agent 3 core: incident correlation, evidence graph and deterministic root-cause ranking (with a skeptic).

Incident    = a run of consecutive REAL_ANOMALY windows (gaps of <= 1 window are merged).
Node        = the unit that can be a cause: service (BGL: KERNEL, APP, MMCS ...), else component
              (OpenStack: nova.compute.manager ...), else entity (SSH: source IP).
Onset       = first fine-grained bin in [incident start - lookback, incident end] where the node's trouble
              lines exceed max(3, 3 x its own average per bin). Chronic background noise does not count.
Edges       = temporal  : A's onset precedes B's (within the incident span)
              observed  : temporal + A and B touched the same entity (node / VM / request / IP)
              confirmed : observed or temporal, and B's trouble lines carry ground-truth alert labels
              inferred  : (global graph) the same direction in >= 3 incidents with >= 70% consistency
Root cause  = score 0.4 precedence + 0.3 downstream reach + 0.2 evidence volume + 0.1 new error message.
Skeptic     = for every hypothesis, the concrete reasons it might be wrong; the call is 'weak' if the
              runner-up is within 0.10 or only one node is involved. No LLM anywhere in this module.

There is no root-cause ground truth in Loghub, so accuracy cannot be measured. For labelled data we
report a proxy: how often the top cause's onset lines are labelled alerts, vs. picking the noisiest node.
"""
from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from . import metrics as M
from .anomaly import DetectionResult, _epoch, _utc
from .models import (CorrelationEdge, Evidence, IncidentCorrelation, KeyEventType, RootCauseHypothesis,
                     TimelineEvent)
from .storage import connect

WEIGHTS = {"precedence": 0.4, "reach": 0.3, "evidence": 0.2, "novelty": 0.1}
MAX_NODES = 8
CLOSE_CALL = 0.10
STRONG_MARGIN = 0.25

_TROUBLE_SQL = (f"(level IN ('WARN','ERROR','FATAL') OR regexp_matches(message, '(?i){M.EVENT_PATTERNS[KeyEventType.FAILURE]}')"
                f" OR regexp_matches(message, '(?i){M.EVENT_PATTERNS[KeyEventType.TIMEOUT]}')"
                f" OR regexp_matches(message, '(?i){M.EVENT_PATTERNS[KeyEventType.SECURITY]}'))")
_LABEL_SQL = M._LABEL_ANOM


# --------------------------------------------------------------------------- incidents
def incidents_from_windows(res: DetectionResult, gap_windows: int = 1) -> pd.DataFrame:
    w = res.windows.loc[res.windows["real_flag"], ["window_start", "window_end", "hybrid_score"]].copy()
    if w.empty:
        return pd.DataFrame(columns=["incident", "t0", "t1", "windows", "peak"])
    w["s"] = _epoch(w["window_start"])
    w["e"] = _epoch(w["window_end"])
    w = w.sort_values("s")
    new = w["s"] - w["e"].shift() > gap_windows * res.window_s
    w["incident"] = new.cumsum()
    g = w.groupby("incident").agg(t0=("s", "min"), t1=("e", "max"), windows=("s", "size"), peak=("hybrid_score", "max"))
    return g.reset_index()


def choose_node_kind(ds_dir: Path) -> str:
    con = connect(ds_dir)
    try:
        n_svc, n_comp = con.execute(f"""
            SELECT count(DISTINCT service), count(DISTINCT component) FROM records
            WHERE {_TROUBLE_SQL} AND ts_epoch IS NOT NULL""").fetchone()
    finally:
        con.close()
    return "service" if n_svc >= 3 else "component" if n_comp >= 3 else "entity"


# --------------------------------------------------------------------------- per-bin trouble counts
def _bin_counts(ds_dir: Path, inc: pd.DataFrame, node_col: str, bin_s: float, lookback_s: float) -> pd.DataFrame:
    con = connect(ds_dir)
    try:
        con.register("inc", inc[["incident", "t0", "t1"]])
        df = con.execute(f"""
            WITH r AS (
                SELECT {node_col} AS node, ts_epoch, ts, line_no, source_file, raw, template_id, service,
                       is_novel_template AS novel, {_LABEL_SQL} AS labelled, entity_id
                FROM records WHERE ts_epoch IS NOT NULL AND {node_col} IS NOT NULL AND {_TROUBLE_SQL})
            SELECT i.incident, r.node, floor((r.ts_epoch - (i.t0 - {lookback_s})) / {bin_s})::INT AS b,
                   count(*) AS n, bool_or(r.novel) AS novel, sum(r.labelled::INT) AS labelled,
                   min(r.ts_epoch) AS first_t, min_by(r.line_no, r.ts_epoch) AS line_no,
                   min_by(r.source_file, r.ts_epoch) AS source_file, min_by(r.raw, r.ts_epoch) AS raw,
                   min_by(r.ts, r.ts_epoch) AS ts, min_by(r.template_id, r.ts_epoch) AS template_id,
                   min_by(r.service, r.ts_epoch) AS service,
                   list(DISTINCT r.entity_id) FILTER (WHERE r.entity_id IS NOT NULL) AS entities
            FROM r JOIN inc i ON r.ts_epoch >= i.t0 - {lookback_s} AND r.ts_epoch < i.t1
            GROUP BY 1, 2, 3""").df()
        span = con.execute("SELECT max(ts_epoch) - min(ts_epoch) FROM records").fetchone()[0] or 1.0
        base = con.execute(f"""
            SELECT {node_col} AS node, count(*) AS n FROM records
            WHERE ts_epoch IS NOT NULL AND {node_col} IS NOT NULL AND {_TROUBLE_SQL} GROUP BY 1""").df()
    finally:
        con.close()
    base["per_bin"] = base["n"] / max(span / bin_s, 1.0)
    return df.merge(base[["node", "per_bin"]], on="node", how="left")


# --------------------------------------------------------------------------- one incident
def _analyse(inc_row, g: pd.DataFrame, ds: str, node_kind: str, labelled_data: bool) -> IncidentCorrelation | None:
    g = g.copy()
    g["thr"] = np.maximum(3.0, 3.0 * g["per_bin"].fillna(0))
    hot = g[g["n"] > g["thr"]]
    if hot.empty:
        return None
    onset_idx = hot.sort_values(["first_t", "node"]).groupby("node").head(1).set_index("node")
    nodes = list(onset_idx.index)
    # totals after onset, per node
    tot = {}
    for nd in nodes:
        sub = g[(g["node"] == nd) & (g["b"] >= onset_idx.loc[nd, "b"])]
        ents = set()
        for e in sub["entities"]:
            if isinstance(e, (list, np.ndarray)):
                ents.update(e)
        tot[nd] = {"lines": int(sub["n"].sum()), "novel": bool(sub["novel"].any()),
                   "labelled": int(sub["labelled"].fillna(0).sum()), "entities": ents}
    # keep the most relevant nodes (entities can be hundreds of IPs)
    n_all = len(nodes)
    nodes = sorted(nodes, key=lambda nd: (-tot[nd]["lines"], nd))[:MAX_NODES]
    onset = {nd: float(onset_idx.loc[nd, "first_t"]) for nd in nodes}
    onset_bin = {nd: int(onset_idx.loc[nd, "b"]) for nd in nodes}

    # ---- edges inside the incident
    edges: list[CorrelationEdge] = []
    G = nx.DiGraph()
    G.add_nodes_from(nodes)
    for a in nodes:
        for b in nodes:
            if node_kind == "entity" or a == b or onset_bin[a] >= onset_bin[b]:
                continue  # entities (e.g. client IPs) are independent sources: no cause->effect arrows  # same bin = order unknown; only strictly earlier onsets get an arrow
            shared = len(tot[a]["entities"] & tot[b]["entities"]) if node_kind != "entity" else 0
            kind = "observed" if shared else "temporal"
            if labelled_data and tot[b]["labelled"] > 0:
                kind = "confirmed"
            edges.append(CorrelationEdge(source=str(a), target=str(b), kind=kind,
                                         lag_seconds=round(onset[b] - onset[a], 1), shared_entities=shared,
                                         weight=round(1.0 / (1.0 + (onset[b] - onset[a]) / 600.0), 3)))
            G.add_edge(a, b)

    # ---- score hypotheses
    order = sorted(nodes, key=lambda nd: (onset_bin[nd], nd))
    first_bin = onset_bin[order[0]]
    n = len(nodes)
    ranks = {nd: sorted({onset_bin[x] for x in nodes}).index(onset_bin[nd]) for nd in nodes}
    n_ranks = max(ranks.values()) + 1
    max_ev = max(math.log1p(tot[nd]["lines"]) for nd in nodes) or 1.0
    hyps = []
    for nd in nodes:
        down = sorted(nx.descendants(G, nd))
        parts = {
            "precedence": 1.0 if n_ranks == 1 else 1.0 - ranks[nd] / (n_ranks - 1),
            "reach": len(down) / (n - 1) if n > 1 else 0.0,
            "evidence": math.log1p(tot[nd]["lines"]) / max_ev,
            "novelty": 1.0 if tot[nd]["novel"] else 0.0,
        }
        if node_kind == "entity":  # independent sources: rank by volume only
            parts = {"precedence": 0.0, "reach": 0.0, "evidence": parts["evidence"], "novelty": parts["novelty"]}
            score = parts["evidence"]
        else:
            score = sum(WEIGHTS[k] * v for k, v in parts.items())
        o = onset_idx.loc[nd]
        ev = Evidence(source_file=o["source_file"], line_no=int(o["line_no"]), raw=o["raw"], ts=_utc(o["ts"]),
                      service=o["service"], template_id=int(o["template_id"]) if pd.notna(o["template_id"]) else None)
        against = []
        if onset_bin[nd] > first_bin:
            against.append(f"its trouble started {onset[nd] - onset[order[0]]:.0f} s after {order[0]}")
        ties = [x for x in nodes if x != nd and onset_bin[x] == onset_bin[nd]]
        if ties and onset_bin[nd] == first_bin:
            against.append(f"started in the same instant as {', '.join(map(str, ties[:3]))}: order cannot be decided")
        if n > 1 and not down and node_kind != "entity":
            against.append("no other component's trouble followed it")
        if tot[nd]["lines"] < 5:
            against.append(f"only {tot[nd]['lines']} trouble lines")
        if labelled_data and tot[nd]["labelled"] == 0:
            against.append("none of its lines are ground-truth alerts")
        hyps.append(RootCauseHypothesis(
            component=str(nd), evidence_score=round(score, 4), supporting=[ev], reasons_against=against,
            first_trouble_ts=_utc(o["ts"]), trouble_lines=tot[nd]["lines"], downstream=[str(d) for d in down],
            score_parts={k: round(v, 3) for k, v in parts.items()}))
    hyps.sort(key=lambda h: (-h.evidence_score, h.first_trouble_ts or 0, h.component))
    for i, h in enumerate(hyps, 1):
        h.rank = i

    # ---- skeptic verdict
    top = hyps[0]
    if node_kind == "entity":
        for h in hyps:
            h.reasons_against = [r for r in h.reasons_against if "after" not in r and "same instant" not in r]
        conf = "weak"
        sk = (f"{n_all} separate sources (such as client addresses) were active at once. One source does not cause "
              f"another, so no root-cause chain is claimed; they are ranked by trouble volume only, "
              f"led by {top.component} with {top.trouble_lines} trouble lines.")
    elif len(hyps) == 1:
        conf, sk = "weak", (f"Only {top.component} showed elevated trouble, so there is nothing to compare it with; "
                            "it is the most likely origin by default, not by evidence.")
    else:
        ru = hyps[1]
        margin = top.evidence_score - ru.evidence_score
        lost = [r for r in ru.reasons_against if r not in top.reasons_against] or ["lower combined score"]
        if margin < CLOSE_CALL:
            conf = "weak"
            sk = (f"Too close to call: {top.component} ({top.evidence_score:.2f}) vs {ru.component} "
                  f"({ru.evidence_score:.2f}).")
        else:
            conf = "strong" if margin >= STRONG_MARGIN and not top.reasons_against else "moderate"
            sk = f"{top.component} ({top.evidence_score:.2f}) ranks above {ru.component} ({ru.evidence_score:.2f})."
        sk += f" Runner-up {ru.component}: {'; '.join(lost)}."
        if top.reasons_against:
            sk += f" Doubts about {top.component}: {'; '.join(top.reasons_against)}."

    # ---- timeline: each node's onset, plus its first never-seen-before error line if different
    tl = [TimelineEvent(ts=h.first_trouble_ts, component=h.component,
                        what=f"{h.component} trouble begins ({h.trouble_lines} trouble lines follow)",
                        evidence=h.supporting[0]) for h in hyps if h.first_trouble_ts]
    tl.sort(key=lambda e: (e.ts, e.component))

    label_ok = (tot[top.component if top.component in tot else nodes[0]]["labelled"] > 0) if labelled_data else None
    return IncidentCorrelation(
        incident_id=f"{ds}-I{int(inc_row.t0)}", dataset=ds, start=_utc(pd.Timestamp(inc_row.t0, unit="s", tz="UTC")),
        end=_utc(pd.Timestamp(inc_row.t1, unit="s", tz="UTC")), windows=int(inc_row.windows),
        peak_score=round(float(inc_row.peak), 4), node_kind=node_kind, involved=[str(x) for x in order],
        edges=edges, hypotheses=hyps, timeline=tl[:12], skeptic=sk, confidence=conf, label_confirmed=label_ok)


# --------------------------------------------------------------------------- dataset level
def global_graph(incs: list[IncidentCorrelation], min_incidents: int = 3, min_consistency: float = 0.7
                 ) -> list[CorrelationEdge]:
    """Aggregate per-incident arrows; repeated, consistent directions become 'inferred' edges."""
    cnt: dict[tuple[str, str], list[CorrelationEdge]] = defaultdict(list)
    for inc in incs:
        for e in inc.edges:
            cnt[(e.source, e.target)].append(e)
    out = []
    for (a, b), es in cnt.items():
        back = len(cnt.get((b, a), []))
        cons = len(es) / (len(es) + back)
        if len(es) < 2:
            continue
        kinds = {e.kind for e in es}
        kind = ("inferred" if len(es) >= min_incidents and cons >= min_consistency else
                "confirmed" if "confirmed" in kinds else "observed" if "observed" in kinds else "temporal")
        out.append(CorrelationEdge(source=a, target=b, kind=kind,
                                   lag_seconds=round(float(np.median([e.lag_seconds or 0 for e in es])), 1),
                                   shared_entities=int(np.median([e.shared_entities for e in es])),
                                   weight=round(cons * math.log1p(len(es)), 3), incidents=len(es),
                                   consistency=round(cons, 3)))
    out.sort(key=lambda e: (-e.incidents, e.source, e.target))
    return out


def rca_proxy(incs: list[IncidentCorrelation]) -> dict:
    """No root-cause ground truth exists. Proxy on labelled data: is the top cause's trouble made of labelled
    alert lines, compared with (a) the noisiest node and (b) a random involved node?"""
    conf = {c: sum(i.confidence == c for i in incs) for c in ("strong", "moderate", "weak")}
    base = {"incidents": len(incs), "multi_node_incidents": sum(len(i.hypotheses) > 1 for i in incs),
            "confidence": conf}
    lab = [i for i in incs if i.label_confirmed is not None and len(i.hypotheses) > 1]
    if not lab:
        return base
    top_ok = sum(bool(i.label_confirmed) for i in lab)
    noisy_ok = rand_ok = 0.0
    for i in lab:
        noisy = max(i.hypotheses, key=lambda h: h.trouble_lines)
        noisy_ok += "none of its lines are ground-truth alerts" not in noisy.reasons_against
        rand_ok += np.mean(["none of its lines are ground-truth alerts" not in h.reasons_against for h in i.hypotheses])
    return {**base, "labelled_multi_node_incidents": len(lab),
            "top_cause_labelled_rate": round(top_ok / len(lab), 3),
            "noisiest_node_labelled_rate": round(noisy_ok / len(lab), 3),
            "random_node_labelled_rate": round(rand_ok / len(lab), 3)}


def correlate(ds_dir: str | Path, res: DetectionResult, lookback_windows: int = 3, bins_per_window: int = 5
              ) -> tuple[list[IncidentCorrelation], list[CorrelationEdge], dict]:
    ds_dir = Path(ds_dir)
    inc = incidents_from_windows(res)
    if inc.empty:
        return [], [], {"incidents": 0}
    kind = choose_node_kind(ds_dir)
    col = {"service": "service", "component": "component", "entity": "entity_id"}[kind]
    bin_s = max(res.window_s / bins_per_window, 1.0)
    counts = _bin_counts(ds_dir, inc, col, bin_s, lookback_windows * res.window_s)
    labelled_data = bool(res.windows["label_anomalous_count"].fillna(0).sum() > 0)
    out = []
    for row in inc.itertuples(index=False):
        g = counts[counts["incident"] == row.incident]
        if g.empty:
            continue
        r = _analyse(row, g, res.dataset, kind, labelled_data)
        if r is not None:
            out.append(r)
    return out, global_graph(out), rca_proxy(out)


def top_incidents(incs: list[IncidentCorrelation], n: int = 30) -> list[IncidentCorrelation]:
    """Incidents shown in reports: ones with competing causes first, then by peak score."""
    return sorted(incs, key=lambda i: (len(i.hypotheses) < 2, -i.peak_score))[:n]
