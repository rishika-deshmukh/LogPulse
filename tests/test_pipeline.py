"""M5: Day 1 orchestrator end-to-end on the samples, offline."""
import json
from pathlib import Path

import pytest

from logpulse.config import Settings
from logpulse.models import Day1Insights
from logpulse.orchestrator import run_day1
from logpulse.reporter import verdicts
from logpulse.models import DetectionScore

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / "data" / "samples"


@pytest.fixture(scope="module")
def day1(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("run")
    s = Settings(logpulse_data_dir=tmp / "data", logpulse_output_dir=tmp / "out", llm_cache_dir=tmp / "cache",
                 groq_api_key="", gemini_api_key="")
    ins, ctx = run_day1([str(S / "bgl_sample.log"), str(S / "openssh_2k.log"), str(S / "spark_2k.log")],
                        no_llm=True, settings=s)
    return ins, ctx, tmp / "out"


def test_pipeline_runs_all_agents_ok(day1):
    ins, ctx, _ = day1
    assert [t.agent for t in ctx.trace] == ["log_parser", "anomaly_detector", "correlator", "predictor", "advisor", "reporter"]
    assert all(t.status == "ok" for t in ctx.trace)
    assert not any(t.llm_used for t in ctx.trace)


def test_outputs_written_and_valid(day1):
    ins, _, out = day1
    data = json.loads((out / "day1_insights.json").read_text(encoding="utf-8"))
    again = Day1Insights.model_validate(data)
    assert {p.dataset for p in again.datasets} == {"bgl_sample", "openssh_2k", "spark_2k"}
    md = (out / "DAY1_CHECKPOINT.md").read_text(encoding="utf-8")
    for section in ("## Datasets", "## Anomalies", "## Validation", "## Early warnings", "## Entity risk",
                    "## Root-cause analysis", "## Recommendations", "## Prediction", "## Agent trace", "## Day 1 checklist", "## Known limitations"):
        assert section in md


def test_every_reported_anomaly_has_evidence_and_no_llm_text(day1):
    ins, _, _ = day1
    assert ins.anomalies
    assert all(a.evidence and a.classification == "REAL_ANOMALY" for a in ins.anomalies)
    assert all(a.narrative is None for a in ins.anomalies) and ins.narrative is None


def test_entity_risks_and_scores(day1):
    ins, _, _ = day1
    assert any(r.dataset == "openssh_2k" and r.entity_type == "ip" and r.risk_indicator == "HIGH"
               for r in ins.entity_risks)
    assert any(s.dataset == "bgl_sample" and s.detector == "hybrid" for s in ins.detection_scores)


def test_bad_target_fails_cleanly(tmp_path):
    s = Settings(logpulse_data_dir=tmp_path / "d", logpulse_output_dir=tmp_path / "o", llm_cache_dir=tmp_path / "c")
    ins, ctx = run_day1(["no_such_dataset"], no_llm=True, settings=s)
    assert ctx.trace[0].status == "error" and "no_such_dataset" in ctx.trace[0].notes[0]
    assert (tmp_path / "o" / "DAY1_CHECKPOINT.md").exists()  # failure is still reported


def _score(**kw):
    base = dict(dataset="d", level="window", precision=0.5, recall=0.5, f1=0.5, windows_evaluated=10,
                incidents_total=100, incidents_detected=50)
    base.update(kw)
    return DetectionScore(**base)


def test_verdicts_are_honest():
    v = " ".join(verdicts([_score(detector="hybrid", f1=0.4, incidents_warned_early=36,
                                  early_warnings_expected_by_chance=65.0, median_lead_time_min=-2.3),
                           _score(detector="static_threshold", f1=0.6)]))
    assert "WORSE" in v and "NO early-warning skill" in v and "after incident onset" in v
    v2 = " ".join(verdicts([_score(detector="hybrid", incidents_total=2, incidents_warned_early=1,
                                   early_warnings_expected_by_chance=0.3)]))
    assert "too few" in v2 and "some early-warning skill" not in v2


def test_summary_is_plain_english(day1):
    ins, _, _ = day1
    assert "templates" not in ins.summary and "hybrid" not in ins.summary
    assert "openssh_2k.log (SSH server login log)" in ins.summary or "openssh_2k (SSH server login log)" in ins.summary


def test_incidents_cite_real_lines(day1):
    ins, ctx, _ = day1
    assert ins.rca_scores and set(ins.correlation_graph) == set(ins.rca_scores)
    for inc in ins.incidents:
        assert inc.hypotheses and [h.rank for h in inc.hypotheses] == list(range(1, len(inc.hypotheses) + 1))
        for h in inc.hypotheses:
            e = h.supporting[0]
            src = Path(e.source_file) if Path(e.source_file).is_absolute() else S / e.source_file
            lines = src.read_text(encoding="utf-8", errors="replace").splitlines()
            assert lines[e.line_no - 1].rstrip("\r") == e.raw
