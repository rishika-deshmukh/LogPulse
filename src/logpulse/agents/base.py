"""Agent base: every agent is deterministic Python plus optional grounded LLM prose, and leaves a trace."""
from __future__ import annotations

import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import Settings, get_settings
from ..llm import LLMClient, LLMResult
from ..models import AgentTrace


@dataclass
class RunContext:
    """Shared state passed along the agent pipeline."""

    settings: Settings = field(default_factory=get_settings)
    llm: LLMClient | None = None
    datasets: list[str] = field(default_factory=list)           # dataset names (after parsing)
    ds_dirs: dict[str, Path] = field(default_factory=dict)
    state: dict[str, Any] = field(default_factory=dict)          # per-agent outputs
    trace: list[AgentTrace] = field(default_factory=list)

    @property
    def processed_dir(self) -> Path:
        return self.settings.processed_dir

    @property
    def output_dir(self) -> Path:
        return self.settings.logpulse_output_dir


class Agent:
    name = "agent"

    def run(self, ctx: RunContext) -> AgentTrace:
        tr = AgentTrace(agent=self.name, started_at=datetime.now(timezone.utc))
        try:
            self.execute(ctx, tr)
        except Exception as e:
            tr.status = "error"
            tr.notes.append(f"{type(e).__name__}: {e}")
            tr.notes.append(traceback.format_exc(limit=3))
        tr.finished_at = datetime.now(timezone.utc)
        ctx.trace.append(tr)
        return tr

    def execute(self, ctx: RunContext, tr: AgentTrace) -> None:  # pragma: no cover
        raise NotImplementedError

    @staticmethod
    def record_llm(tr: AgentTrace, res: LLMResult) -> None:
        """Fold one LLM call's outcome into the trace (any grounding failure marks the trace failed)."""
        if res.provider:
            tr.llm_used = True
            tr.llm_provider = res.provider
        if res.grounded is not None:
            tr.grounding_passed = res.grounded if tr.grounding_passed in (None, True) else False
        for a in res.attempts:
            tr.notes.append(f"llm fallback: {a}")
        if res.grounded is False:
            tr.notes.append(f"llm text rejected by grounding validator (unsupported: {res.unsupported[:5]}); "
                            "deterministic text used")
