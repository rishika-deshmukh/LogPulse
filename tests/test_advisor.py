"""M9: playbook advisor and read-only Q&A (offline, no LLM)."""
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from logpulse.advisor import PLAYBOOKS, _recommend, fallback_answer, route
from logpulse.explain import KB


def test_every_playbook_trigger_is_a_real_knowledge_key():
    keys = {k.key for k in KB}
    for pb in PLAYBOOKS:
        assert set(pb.triggers) <= keys, pb.id


def test_recommend_is_bound_to_playbooks_and_scored_by_coverage():
    df = pd.DataFrame([
        {"template": "Failed password for <*> from <IP> port <NUM> ssh2", "raw": "Failed password for root from 1.2.3.4 port 22 ssh2",
         "n": 90, "line_no": 5, "source_file": "a.log"},
        {"template": "something unknown", "raw": "something unknown", "n": 10, "line_no": 9, "source_file": "a.log"},
    ])
    recs = _recommend(df, 1.0, "here")
    assert [r.playbook_id for r in recs] == ["PB-SEC-BRUTE"]
    assert recs[0].confidence == 0.9 and "90 of 100" in recs[0].expected_impact
    assert recs[0].evidence[0].line_no == 5
    assert _recommend(df, 0.6, "here")[0].confidence == 0.54


@pytest.mark.parametrize("q,tool", [
    ("why did the system fail?", "root_cause"), ("what should we do about it", "advice"),
    ("can you predict the next failure", "prediction"), ("which node is worst", "sources"),
    ("how accurate is this", "accuracy"), ("find 'link has been severed'", "search"),
    ("tell me about 10.0.0.5", "entity"), ("hello", "overview"),
])
def test_routing(q, tool):
    assert tool in route(q)


def test_fallback_answer_without_llm():
    g = {"facts": {"search": {"text": "x", "matching_lines": 3}}}
    assert "3 lines contain 'x'" in fallback_answer(g)


def test_ask_endpoint_offline(tmp_path):
    from logpulse.api.app import create_app
    from logpulse.config import Settings
    from logpulse.orchestrator import run_day1
    s = Settings(logpulse_data_dir=tmp_path / "d", logpulse_output_dir=tmp_path / "o", llm_cache_dir=tmp_path / "c",
                 groq_api_key="", gemini_api_key="")
    S = Path(__file__).resolve().parents[1] / "data" / "samples"
    ins, _ = run_day1([str(S / "openssh_2k.log")], no_llm=True, settings=s)
    assert ins.recommendations["openssh_2k"][0].playbook_id == "PB-SEC-BRUTE"
    c = TestClient(create_app(s))
    r = c.post("/api/ask", json={"question": "what should we do?", "dataset": "openssh_2k", "no_llm": True}).json()
    assert r["llm"] is False and "advice" in r["tools"] and "PB" not in r["answer"][:0] and r["answer"]
    r = c.post("/api/ask", json={"question": "find 'Failed password'", "dataset": "openssh_2k", "no_llm": True}).json()
    assert r["evidence"] and all("Failed password" in e["raw"] for e in r["evidence"])
    assert c.post("/api/ask", json={"question": "", "dataset": "openssh_2k"}).status_code == 400


def test_date_routing():
    from logpulse.advisor import find_date
    assert find_date("what happened on 4 Jun?") == (None, 6, 4)
    assert find_date("2005-12-26 failures") == (2005, 12, 26)
    assert find_date("June 4th") == (None, 6, 4)
    assert route("why did it fail on 4 Jun")[0] == "date"
