"""LangGraph wrapper over the same agent objects (M10). Nothing is rewritten: each graph node runs one Agent.

parser -> detector -> correlator -> predictor -> advisor -> reporter
Any agent that ends in status 'error' routes straight to the reporter, so a failure is still written to the report.
If langgraph is not installed, `available()` is False and the orchestrator runs the same sequence in plain Python.
"""
from __future__ import annotations

from typing import Any, TypedDict

from .agents.base import Agent, RunContext


class GraphState(TypedDict, total=False):
    ctx: Any          # RunContext (shared, mutable; agents append their trace to it)
    failed: bool
    steps: list[str]


def available() -> bool:
    try:
        import langgraph.graph  # noqa: F401
        return True
    except Exception:
        return False


def build(agents: list[Agent], reporter: Agent):
    from langgraph.graph import END, START, StateGraph

    g = StateGraph(GraphState)

    def node(agent: Agent):
        def run(state: GraphState) -> GraphState:
            tr = agent.run(state["ctx"])
            return {"failed": state.get("failed", False) or tr.status == "error",
                    "steps": state.get("steps", []) + [agent.name]}
        return run

    names = [a.name for a in agents]
    for a in agents:
        g.add_node(a.name, node(a))
    g.add_node(reporter.name, node(reporter))
    g.add_edge(START, names[0])
    for cur, nxt in zip(names, names[1:] + [reporter.name]):
        g.add_conditional_edges(cur, lambda s, nxt=nxt: reporter.name if s.get("failed") else nxt,
                                {nxt: nxt, reporter.name: reporter.name} if nxt != reporter.name else {reporter.name: reporter.name})
    g.add_edge(reporter.name, END)
    return g.compile()


def run_graph(ctx: RunContext, agents: list[Agent], reporter: Agent) -> GraphState:
    app = build(agents, reporter)
    return app.invoke({"ctx": ctx, "failed": False, "steps": []})


def mermaid(agents: list[Agent], reporter: Agent) -> str:
    """Diagram of the agent graph (for the README / dashboard)."""
    try:
        return build(agents, reporter).get_graph().draw_mermaid()
    except Exception:
        chain = " --> ".join([a.name for a in agents] + [reporter.name])
        return f"graph LR\n  {chain}"
