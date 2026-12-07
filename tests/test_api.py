"""M6: API endpoints, evidence read-back, upload job isolation. Offline."""
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from logpulse.api.app import create_app
from logpulse.config import Settings
from logpulse.orchestrator import run_day1

S = Path(__file__).resolve().parents[1] / "data" / "samples"


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("api")
    s = Settings(logpulse_data_dir=tmp / "data", logpulse_output_dir=tmp / "out", llm_cache_dir=tmp / "c",
                 groq_api_key="", gemini_api_key="", logpulse_max_upload_mb=1)
    run_day1([str(S / "openssh_2k.log"), str(S / "bgl_sample.log")], no_llm=True, settings=s)
    with TestClient(create_app(s)) as c:
        c.tmp = tmp
        yield c


def test_health_and_datasets(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["llm_providers"] == []
    assert {d["dataset"] for d in client.get("/api/datasets").json()} == {"openssh_2k", "bgl_sample"}


def test_insights_and_checkpoint(client):
    ins = client.get("/api/insights").json()
    assert {d["dataset"] for d in ins["datasets"]} == {"openssh_2k", "bgl_sample"}
    assert "# LogPulse" in client.get("/api/checkpoint").text


def test_windows_series_is_aligned(client):
    w = client.get("/api/datasets/bgl_sample/windows").json()
    n = len(w["t"])
    assert n > 0 and all(len(w[k]) == n for k in ("log_count", "error_count", "classification", "score"))
    assert w["t"] == sorted(w["t"]) and w["t"][0] > 1.1e12  # epoch ms in 2005
    assert "REAL_ANOMALY" in w["classification"]


def test_evidence_roundtrip_matches_anomaly_citation(client):
    a = client.get("/api/datasets/openssh_2k/anomalies", params={"classification": "REAL_ANOMALY"}).json()[0]
    e = a["evidence"][0]
    r = client.get("/api/datasets/openssh_2k/evidence",
                   params={"source_file": e["source_file"], "line_no": e["line_no"], "context": 2}).json()
    cited = [l for l in r["lines"] if l["cited"]]
    assert len(cited) == 1 and cited[0]["raw"] == e["raw"] and len(r["lines"]) == 5


def test_bad_inputs_rejected(client):
    assert client.get("/api/datasets/..%2Fetc/windows").status_code in (400, 404)
    assert client.get("/api/datasets/nope/windows").status_code == 404
    assert client.get("/api/insights", params={"run": "../../x"}).status_code == 400
    assert client.post("/api/upload", files={"file": ("x.exe", b"MZ")}).status_code == 400
    big = b"x" * (1024 * 1024 + 10)
    assert client.post("/api/upload", files={"file": ("big.log", big)}).status_code == 413


def test_upload_runs_isolated_job(client):
    data = (S / "openssh_2k.log").read_bytes()
    j = client.post("/api/upload", params={"no_llm": "true"}, files={"file": ("my ssh.log", data)}).json()
    for _ in range(120):
        st = client.get(f"/api/jobs/{j['id']}").json()
        if st["status"] in ("done", "error"):
            break
        time.sleep(0.5)
    assert st["status"] == "done", st
    run_ins = client.get("/api/insights", params={"run": j["id"]}).json()
    assert [d["dataset"] for d in run_ins["datasets"]] == st["datasets"]
    assert st["datasets"][0].startswith("upload_")
    # the main report is untouched by the upload
    main = client.get("/api/insights").json()
    assert {d["dataset"] for d in main["datasets"]} == {"openssh_2k", "bgl_sample"}


def test_dashboard_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "LogPulse" in r.text
    assert client.get("/static/app.js").status_code == 200
