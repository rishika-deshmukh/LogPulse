"""Day 1 orchestrator: Log Parser -> Anomaly Detector -> Correlator -> Predictor -> Advisor -> Reporter (sequential; LangGraph on Day 2)."""
from __future__ import annotations

from .agents.anomaly_agent import AnomalyAgent
from .agents.advisor_agent import AdvisorAgent
from .agents.base import RunContext
from .agents.correlation_agent import CorrelationAgent
from .agents.prediction_agent import PredictionAgent
from .agents.parser_agent import ParserAgent
from .config import get_settings
from .llm import LLMClient
from .models import Day1Insights
from .reporter import ReporterAgent


def run_day1(targets: list[str], no_llm: bool | None = None, reparse: bool = False,
             max_lines: int | None = None, narrate_top: int = 3, settings=None) -> tuple[Day1Insights | None, RunContext]:
    s = settings or get_settings()
    ctx = RunContext(settings=s, llm=LLMClient(s, no_llm=no_llm))
    pipeline = [ParserAgent(targets, reparse=reparse, max_lines=max_lines), AnomalyAgent(narrate_top), CorrelationAgent(), PredictionAgent(), AdvisorAgent(),
                ReporterAgent()]
    for agent in pipeline:
        tr = agent.run(ctx)
        if tr.status == "error" and not isinstance(agent, ReporterAgent):
            ReporterAgent().run(ctx)  # still write what we have, so the failure is visible in the report
            break
    return ctx.state.get("insights"), ctx
