"""Orchestrator: Log Parser -> Anomaly Detector -> Correlator -> Predictor -> Advisor -> Reporter.

Runs as a LangGraph state graph when langgraph is installed (engine="auto"/"langgraph"), else as the same
sequence in plain Python. Both use the very same agent objects and produce identical outputs.
"""
from __future__ import annotations

# Import the agents and shared project components.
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


# Creates all agents and the reporter.
def agents_for(targets: list[str], reparse: bool = False, max_lines: int | None = None, narrate_top: int = 3):
    return [ParserAgent(targets, reparse=reparse, max_lines=max_lines), AnomalyAgent(narrate_top),
            CorrelationAgent(), PredictionAgent(), AdvisorAgent()], ReporterAgent()


# Runs the complete pipeline.
def run_day1(targets: list[str], no_llm: bool | None = None, reparse: bool = False,
             max_lines: int | None = None, narrate_top: int = 3, settings=None,
             engine: str = "auto") -> tuple[Day1Insights | None, RunContext]:
    from . import graph

    # Load settings and create the shared context.
    s = settings or get_settings()
    ctx = RunContext(settings=s, llm=LLMClient(s, no_llm=no_llm))

    # Create the agents and reporter.
    agents, reporter = agents_for(targets, reparse, max_lines, narrate_top)

    # Choose LangGraph or plain Python execution.
    use_graph = engine == "langgraph" or (engine == "auto" and graph.available())

    # Record which engine is being used.
    ctx.state["engine"] = "langgraph" if use_graph else "plain"

    if use_graph:
        # Run through LangGraph.
        graph.run_graph(ctx, agents, reporter)
    else:
        # Run agents one by one.
        for agent in agents:
            if agent.run(ctx).status == "error":
                break  # still write what we have, so the failure is visible in the report

        # Generate the report.
        reporter.run(ctx)

    # Return insights and shared context.
    return ctx.state.get("insights"), ctx