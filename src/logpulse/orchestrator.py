"""Orchestrator: Log Parser -> Anomaly Detector -> Correlator -> Predictor -> Advisor -> Reporter.

Runs as a LangGraph state graph when langgraph is installed (engine="auto"/"langgraph"), else as the same
sequence in plain Python. Both use the very same agent objects and produce identical outputs.
"""
from __future__ import annotations

from .agents.advisor_agent import AdvisorAgent
from .agents.anomaly_agent import AnomalyAgent
from .agents.base import RunContext
from .agents.correlation_agent import CorrelationAgent
from .agents.parser_agent import ParserAgent
from .agents.prediction_agent import PredictionAgent
from .config import get_settings
from .llm import LLMClient
from .models import Day1Insights
from .reporter import ReporterAgent


def agents_for(targets: list[str], reparse: bool = False, max_lines: int | None = None, narrate_top: int = 3):
    return [ParserAgent(targets, reparse=reparse, max_lines=max_lines), AnomalyAgent(narrate_top),
            CorrelationAgent(), PredictionAgent(), AdvisorAgent()], ReporterAgent()


def run_day1(targets: list[str], no_llm: bool | None = None, reparse: bool = False,
             max_lines: int | None = None, narrate_top: int = 3, settings=None,
             engine: str = "auto") -> tuple[Day1Insights | None, RunContext]:
    from . import graph

    s = settings or get_settings()
    ctx = RunContext(settings=s, llm=LLMClient(s, no_llm=no_llm))
    agents, reporter = agents_for(targets, reparse, max_lines, narrate_top)
    use_graph = engine == "langgraph" or (engine == "auto" and graph.available())
    ctx.state["engine"] = "langgraph" if use_graph else "plain"
    if use_graph:
        graph.run_graph(ctx, agents, reporter)
    else:
        for agent in agents:
            if agent.run(ctx).status == "error":
                break  # still write what we have, so the failure is visible in the report
        reporter.run(ctx)
    return ctx.state.get("insights"), ctx
