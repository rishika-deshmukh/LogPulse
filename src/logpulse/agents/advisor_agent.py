"""Agent 5: Advisor. Playbook-bound recommendations per log and per incident (deterministic, cited).

Free-form questions are answered by the API's /api/ask using advisor.gather (read-only tools) + grounded LLM prose.
"""
from __future__ import annotations

from ..advisor import advise_dataset, advise_incident
from ..correlator import top_incidents
from ..models import AgentTrace
from .base import Agent, RunContext


class AdvisorAgent(Agent):
    name = "advisor"

    def execute(self, ctx: RunContext, tr: AgentTrace) -> None:
        per_ds, per_inc = {}, {}
        for name in ctx.datasets:
            if name not in ctx.ds_dirs:
                continue
            per_ds[name] = advise_dataset(ctx.ds_dirs[name])
            for inc in top_incidents(ctx.state.get("correlations", {}).get(name, {}).get("incidents", [])):
                recs = advise_incident(ctx.ds_dirs[name], inc)
                if recs:
                    per_inc[inc.incident_id] = recs
            tr.notes.append(f"{name}: {len(per_ds[name])} log-level actions "
                            f"({', '.join(r.playbook_id for r in per_ds[name])})")
        tr.notes.append(f"{len(per_inc)} incidents with playbook actions")
        ctx.state["advice"] = {"datasets": per_ds, "incidents": per_inc}
        tr.outputs = {k: [r.playbook_id for r in v] for k, v in per_ds.items()}
