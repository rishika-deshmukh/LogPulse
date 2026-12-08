"""Agent 4: Prediction. Trains a leak-free incident predictor where labels allow, else a trend-only risk indicator.

Deterministic (no LLM). Every claim is scored on unseen data against a chance baseline (see predictor.py).
"""
from __future__ import annotations

from ..models import AgentTrace
from ..predictor import predict, save
from .base import Agent, RunContext


class PredictionAgent(Agent):
    name = "predictor"

    def execute(self, ctx: RunContext, tr: AgentTrace) -> None:
        out = {}
        for name, res in ctx.state.get("detections", {}).items():
            pr = predict(ctx.ds_dirs[name], res)
            save(pr, ctx.ds_dirs[name])
            out[name] = pr
            m = pr.scores.get("model")
            tr.notes.append(f"{name}: {pr.status}" + (f", warned {m['warned_early']}/{m['incidents']} vs chance "
                                                      f"{m['expected_by_chance']} (p={m['p_value']})" if m else ""))
        ctx.state["predictions"] = out
        tr.outputs = {k: {"status": v.status, "verdict": v.note} for k, v in out.items()}
