"""Explainer: knowledge base matching, per-problem explanation and whole-log takeaways (offline)."""
import json
from pathlib import Path

import pytest

from logpulse.explain import explain_anomaly, match, takeaways


@pytest.mark.parametrize("text,key", [
    ("RAS KERNEL FATAL machine check interrupt (bit=0x1d): L2 dcache unit write data parity error", "bgl_parity"),
    ("ciod: Error reading message prefix on CioStream socket to 1.2.3.4:5, Link has been severed", "bgl_ciod_link"),
    ("ciod: Error loading /x/y: invalid or missing program image, No such file or directory", "bgl_job_path"),
    ("Failed password for invalid user admin from 1.2.3.4 port 22 ssh2", "ssh_failed_pw"),
    ("Invalid user test from 1.2.3.4", "ssh_invalid_user"),
    ("[instance: abc] VM Started (Lifecycle Event)", "os_lifecycle"),
    ("Connection refused by upstream", "gen_conn"),
])
def test_known_messages(text, key):
    assert match(text).key == key


def test_unknown_message_is_honest():
    assert match("all quiet on the western front") is None


def test_explain_and_takeaways_on_pipeline_output(tmp_path):
    from logpulse.config import Settings
    from logpulse.orchestrator import run_day1
    s = Settings(logpulse_data_dir=tmp_path / "d", logpulse_output_dir=tmp_path / "o", llm_cache_dir=tmp_path / "c",
                 groq_api_key="", gemini_api_key="")
    S = Path(__file__).resolve().parents[1] / "data" / "samples"
    ins, ctx = run_day1([str(S / "openssh_2k.log")], no_llm=True, settings=s)
    d = ctx.ds_dirs["openssh_2k"]
    tk = ins.takeaways["openssh_2k"]
    assert tk and "report trouble" in tk[0]
    an = [a for a in json.loads((d / "anomalies.json").read_text()) if a["classification"] == "REAL_ANOMALY"]
    ex = explain_anomaly(d, an[0])
    assert ex["headline"] and ex["caveat"]
    for m in ex["messages"]:
        assert m["count"] > 0 and m["example"]["line_no"] >= 1
