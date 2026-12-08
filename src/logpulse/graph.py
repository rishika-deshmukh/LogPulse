"""LangGraph wrapper over the same agent objects (M10). Nothing is rewritten: each graph node runs one Agent.

parser -> detector -> correlator -> predictor -> advisor -> reporter
Any agent that ends in status 'error' routes straight to the reporter, so a failure is still written to the report.
If langgraph is not installed, `available()` is False and the orchestrator runs the same sequence in plain Python.
"""
from __future__ import annotations

# Types used for the graph state.
from typing import Any, TypedDict

# Base agent and shared context.
from .agents.base import Agent, RunContext


# State shared between graph nodes.
class GraphState(TypedDict, total=False):

    # Shared run context.
    ctx: Any          # RunContext (shared, mutable; agents append their trace to it)

    # Tracks agent failures.
    failed: bool

    # Tracks executed agents.
    steps: list[str]


# Checks if LangGraph is installed.
def available() -> bool:
    try:

        # Check the LangGraph import.
        import langgraph.graph  # noqa: F401

        return True

    except Exception:

        # LangGraph is unavailable.
        return False


# Creates the agent workflow.
def build(agents: list[Agent], reporter: Agent):

    # Graph start, end and state setup.
    from langgraph.graph import END, START, StateGraph

    g = StateGraph(GraphState)

    # Creates a node for each agent.
    def node(agent: Agent):

        def run(state: GraphState) -> GraphState:

            # Execute the agent.
            tr = agent.run(state["ctx"])

            # Update failure status and execution steps.
            return {"failed": state.get("failed", False) or tr.status == "error",
                    "steps": state.get("steps", []) + [agent.name]}

        return run

    # Get agent names.
    names = [a.name for a in agents]

    # Add agent nodes.
    for a in agents:
        g.add_node(a.name, node(a))

    # Add the reporter node.
    g.add_node(reporter.name, node(reporter))

    # Set the first agent as the entry point.
    g.add_edge(START, names[0])

    # Connect agents in sequence.
    for cur, nxt in zip(names, names[1:] + [reporter.name]):

        # Route failures directly to the reporter.
        g.add_conditional_edges(cur, lambda s, nxt=nxt: reporter.name if s.get("failed") else nxt,
                                {nxt: nxt, reporter.name: reporter.name} if nxt != reporter.name else {reporter.name: reporter.name})

    # End after reporting.
    g.add_edge(reporter.name, END)

    # Compile the workflow.
    return g.compile()


# Runs the agent workflow.
def run_graph(ctx: RunContext, agents: list[Agent], reporter: Agent) -> GraphState:

    # Build the graph.
    app = build(agents, reporter)

    # Start with no failures or completed steps.
    return app.invoke({"ctx": ctx, "failed": False, "steps": []})


# Generates a Mermaid workflow diagram.
def mermaid(agents: list[Agent], reporter: Agent) -> str:
    """Diagram of the agent graph (for the README / dashboard)."""
    try:

        # Convert the graph into Mermaid syntax.
        return build(agents, reporter).get_graph().draw_mermaid()

    except Exception:

        # Use a simple diagram if generation fails.
        chain = " --> ".join([a.name for a in agents] + [reporter.name])

        return f"graph LR\n  {chain}"