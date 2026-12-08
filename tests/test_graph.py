"""M10: LangGraph orchestration gives the same result as the plain sequence; failures still reach the reporter."""
from pathlib import Path

import pytest

from logpulse import graph
from logpulse.config import Settings
from logpulse.orchestrator import run_day1

S = Path(__file__).resolve().parents[1] / "data" / "samples"


def _settings(tmp):
    return Settings(logpulse_data_dir=tmp / "d", logpulse_output_dir=tmp / "o", llm_cache_dir=tmp / "c",
                    groq_api_key="", gemini_api_key="")


@pytest.mark.skipif(not graph.available(), reason="langgraph not installed")
def test_langgraph_matches_plain(tmp_path):
    a, ca = run_day1([str(S / "openssh_2k.log")], no_llm=True, settings=_settings(tmp_path / "a"), engine="plain")
    b, cb = run_day1([str(S / "openssh_2k.log")], no_llm=True, settings=_settings(tmp_path / "b"), engine="langgraph")
    assert cb.state["engine"] == "langgraph" and ca.state["engine"] == "plain"
    assert [t.agent for t in ca.trace] == [t.agent for t in cb.trace]
    assert [x.anomaly_id for x in a.anomalies] == [x.anomaly_id for x in b.anomalies]
    assert a.takeaways == b.takeaways and [r.playbook_id for r in a.recommendations["openssh_2k"]] == \
        [r.playbook_id for r in b.recommendations["openssh_2k"]]


@pytest.mark.parametrize("engine", ["plain"] + (["langgraph"] if graph.available() else []))
def test_failure_routes_to_reporter(tmp_path, engine):
    ins, ctx = run_day1([str(tmp_path / "missing.log")], no_llm=True, settings=_settings(tmp_path), engine=engine)
    agents = [t.agent for t in ctx.trace]
    assert agents[0] == "log_parser" and agents[-1] == "reporter" and ctx.trace[0].status == "error"
    assert "anomaly_detector" not in agents
