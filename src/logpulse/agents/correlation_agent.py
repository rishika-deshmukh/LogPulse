"""Agent 3: Correlation. Groups flagged windows into incidents, builds the evidence graph and ranks root causes.

Fully deterministic (no LLM): scores, edges and the skeptic text are computed in Python (see correlator.py).
"""
from __future__ import annotations

from ..correlator import correlate
from ..models import AgentTrace
from .base import Agent, RunContext


class CorrelationAgent(Agent):
    name = "correlator"

    def execute(self, ctx: RunContext, tr: AgentTrace) -> None:
        out = {}
        for name, res in ctx.state.get("detections", {}).items():
            incs, graph, proxy = correlate(ctx.ds_dirs[name], res)
            out[name] = {"incidents": incs, "graph": graph, "proxy": proxy}
            conf = proxy.get("confidence") or {c: sum(i.confidence == c for i in incs) for c in ("strong", "moderate", "weak")}
            tr.notes.append(f"{name}: {len(incs)} incidents, {sum(len(i.hypotheses) > 1 for i in incs)} with competing "
                            f"causes, {sum(e.kind == 'inferred' for e in graph)} recurring links; confidence {conf}")
        ctx.state["correlations"] = out
        tr.outputs = {k: v["proxy"] for k, v in out.items()}
