"""LogPulse API + dashboard. Read-mostly: serves the Day 1 outputs and runs new jobs in the background.

Uploads are stored as data/uploads/upload_<job>_<name> and reported into outputs/runs/<job>/, so a user
upload never overwrites the main OpenStack/BGL report.
"""
from __future__ import annotations

import json
import re
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..anomaly import _epoch
from ..config import Settings, get_settings
from ..storage import list_datasets, load_profile, query

WEB_DIR = Path(__file__).resolve().parents[1] / "web"
ALLOWED_SUFFIXES = {".log", ".txt", ".csv", ".jsonl", ".json", ".gz"}
_RUN_ID = re.compile(r"^[0-9a-f]{12}$")
_NAME = re.compile(r"^[a-z0-9_]+$")


class AskRequest(BaseModel):
    question: str
    dataset: str
    run: str | None = None
    no_llm: bool = False


class RunRequest(BaseModel):
    datasets: list[str] = ["openstack", "bgl"]
    no_llm: bool = False


def create_app(settings: Settings | None = None) -> FastAPI:
    s = settings or get_settings()
    app = FastAPI(title="LogPulse", version="1.0-day1")
    pool = ThreadPoolExecutor(max_workers=1)  # one pipeline at a time: bounded RAM on a laptop
    jobs: dict[str, dict] = {}
    lock = threading.Lock()

    # ------------------------------------------------------------------ helpers
    def out_dir(run: str | None) -> Path:
        if run is None:
            return Path(s.logpulse_output_dir)
        if not _RUN_ID.match(run):
            raise HTTPException(400, "bad run id")
        return Path(s.logpulse_output_dir) / "runs" / run

    def ds_dir(name: str) -> Path:
        if not _NAME.match(name):
            raise HTTPException(400, "bad dataset name")
        d = Path(s.processed_dir) / name
        if not (d / "profile.json").exists():
            raise HTTPException(404, f"dataset {name} not parsed")
        return d

    def submit(kind: str, targets: list[str], no_llm: bool, job_id: str | None = None) -> dict:
        from ..orchestrator import run_day1

        jid = job_id or uuid.uuid4().hex[:12]
        job = {"id": jid, "kind": kind, "targets": [Path(t).name for t in targets], "status": "queued",
               "created_at": datetime.now(timezone.utc).isoformat(), "run": jid, "error": None, "datasets": []}
        with lock:
            jobs[jid] = job

        def work():
            job["status"] = "running"
            try:
                rs = s.model_copy(update={"logpulse_output_dir": Path(s.logpulse_output_dir) / "runs" / jid})
                _, ctx = run_day1(targets, no_llm=no_llm or None, settings=rs)
                errs = [t.notes[0] for t in ctx.trace if t.status == "error" and t.notes]
                job["datasets"] = list(ctx.datasets)
                job["status"] = "error" if errs else "done"
                job["error"] = errs[0] if errs else None
            except Exception as e:  # pragma: no cover - run_day1 already traps agent errors
                job["status"], job["error"] = "error", f"{type(e).__name__}: {e}"
            job["finished_at"] = datetime.now(timezone.utc).isoformat()

        pool.submit(work)
        return job

    # ------------------------------------------------------------------ routes
    @app.get("/api/health")
    def health():
        from ..llm import LLMClient

        c = LLMClient(s)
        return {"status": "ok", "llm_providers": c.available(), "datasets": list_datasets(s.processed_dir)}

    @app.get("/api/datasets")
    def datasets():
        return [json.loads(load_profile(Path(s.processed_dir) / d).model_dump_json())
                for d in list_datasets(s.processed_dir)]

    @app.get("/api/insights")
    def insights(run: str | None = None):
        p = out_dir(run) / "day1_insights.json"
        if not p.exists():
            raise HTTPException(404, "no report yet: run `logpulse run` or POST /api/run")
        return FileResponse(p, media_type="application/json")

    @app.get("/api/checkpoint", response_class=PlainTextResponse)
    def checkpoint(run: str | None = None):
        p = out_dir(run) / "DAY1_CHECKPOINT.md"
        if not p.exists():
            raise HTTPException(404, "no checkpoint yet")
        return p.read_text(encoding="utf-8")

    @app.get("/api/datasets/{name}/windows")
    def windows(name: str):
        d = ds_dir(name)
        files = sorted(d.glob("detections_*s.parquet"))
        if not files:
            raise HTTPException(404, f"no detections for {name}: run detection first")
        cols = ["window_start", "log_count", "error_count", "warn_count", "hybrid_score", "classification",
                "label_anomalous_count", "severity"]
        df = pd.read_parquet(files[0], columns=cols)
        return {
            "dataset": name, "window_s": int(files[0].stem.split("_")[1].rstrip("s")),
            "t": (_epoch(df["window_start"]) * 1000).round().astype("int64").tolist(),  # epoch ms (UTC)
            "log_count": df["log_count"].astype(int).tolist(),
            "error_count": df["error_count"].astype(int).tolist(),
            "warn_count": df["warn_count"].astype(int).tolist(),
            "score": df["hybrid_score"].round(4).fillna(0).tolist(),
            "classification": df["classification"].fillna("").tolist(),
            "severity": df["severity"].fillna("").tolist(),
            "labelled": df["label_anomalous_count"].fillna(0).astype(int).tolist(),
        }

    @app.get("/api/datasets/{name}/risk")
    def risk(name: str, max_points: int = Query(3000, le=20000)):
        """Predicted risk over time (test period only for trained models) + labelled incident onsets."""
        from ..evaluate import incident_onsets, line_labelled

        d = ds_dir(name)
        p = d / "risk.parquet"
        if not p.exists():
            raise HTTPException(404, "no prediction yet")
        df = pd.read_parquet(p).dropna(subset=["risk"]).reset_index(drop=True)
        if len(df) > max_points:  # keep each bucket's max so spikes survive
            b = (df.index // (len(df) / max_points)).astype(int)
            df = df.loc[df.groupby(b)["risk"].idxmax()]
        on = incident_onsets(d) if line_labelled(d) else pd.DataFrame()
        t0 = float(df["t"].min()) if len(df) else 0
        onsets = [int(x * 1000) for x in on["ts_epoch"]] if len(on) else []
        return {"t": (df["t"].astype("int64") * 1000).tolist(), "risk": df["risk"].round(4).tolist(),
                "level": df["risk_level"].tolist(), "onsets": [o for o in onsets if o >= t0 * 1000]}

    @app.get("/api/datasets/{name}/anomalies")
    def anomalies(name: str, classification: str | None = None, limit: int = Query(200, le=2000),
                  window_start: str | None = None):
        p = ds_dir(name) / "anomalies.json"
        if not p.exists():
            raise HTTPException(404, "no anomalies yet")
        items = json.loads(p.read_text())
        if classification:
            items = [a for a in items if a["classification"] == classification]
        if window_start:  # one time slot, e.g. "2005-06-03T23:10" (dashboard: click on a chart point)
            items = [a for a in items if a["window_start"].startswith(window_start[:16])]
        items.sort(key=lambda a: -a["score"])
        return items[:limit]

    @app.get("/api/datasets/{name}/evidence")
    def evidence(name: str, source_file: str, line_no: int = Query(..., ge=1), context: int = Query(3, ge=0, le=20)):
        """The cited line plus neighbours, read back from Parquet, so any citation can be checked."""
        rows = query(ds_dir(name),
                     "SELECT line_no, ts, level, service, template_id, template, raw FROM records "
                     "WHERE source_file = ? AND line_no BETWEEN ? AND ? ORDER BY line_no",
                     [source_file, line_no - context, line_no + context])
        if not any(r["line_no"] == line_no for r in rows):
            raise HTTPException(404, "line not found")
        for r in rows:
            r["ts"] = r["ts"].isoformat() if r["ts"] is not None else None
            r["cited"] = r["line_no"] == line_no
        return {"dataset": name, "source_file": source_file, "lines": rows}

    @app.get("/api/datasets/{name}/explain")
    def explain(name: str, anomaly_id: str, llm: bool = True):
        """What a flagged problem means: messages that rose (vs normal), likely cause, first check.
        Deterministic; optional grounded LLM paragraph on top (cached, PII-masked)."""
        from ..explain import EXPLAIN_TASK, explain_anomaly, llm_facts
        from ..llm import LLMClient, narrate
        from ..reporter import BANNED_JARGON

        d = ds_dir(name)
        p = d / "anomalies.json"
        a = next((x for x in json.loads(p.read_text()) if x["anomaly_id"] == anomaly_id), None) if p.exists() else None
        if a is None:
            raise HTTPException(404, "anomaly not found")
        ex = explain_anomaly(d, a)
        ex["narrative"] = None
        if llm:
            r = narrate(LLMClient(s), EXPLAIN_TASK, llm_facts(ex), 90, banned=BANNED_JARGON)
            ex["narrative"], ex["llm_provider"] = r.text, r.provider
        return ex

    @app.get("/api/datasets/{name}/explain_window")
    def explain_window(name: str, start_ms: int, window_s: float = Query(..., gt=0)):
        """Same explanation for any time slot (used when a flagged slot has no stored anomaly record:
        only the top-scored records are kept, e.g. 500 of BGL's 958 flagged slots). Deterministic, no LLM."""
        from datetime import datetime, timezone

        from ..explain import explain_anomaly

        st = datetime.fromtimestamp(start_ms / 1000, tz=timezone.utc)
        en = datetime.fromtimestamp(start_ms / 1000 + window_s, tz=timezone.utc)
        iso = lambda x: x.strftime("%Y-%m-%dT%H:%M:%SZ")  # noqa: E731
        return explain_anomaly(ds_dir(name), {"anomaly_id": f"{name}-slot-{start_ms}", "window_start": iso(st),
                                              "window_end": iso(en), "entity_ids": [], "signals": []})

    @app.post("/api/ask")
    def ask(req: AskRequest):
        """Read-only Q&A: route the question to fixed tools over the report + logs, then (optionally) let the LLM
        phrase the answer from those facts only; the grounding validator rejects invented numbers/names."""
        from ..advisor import ANSWER_TASK, fallback_answer, gather
        from ..llm import LLMClient, narrate
        from ..reporter import BANNED_JARGON

        q = req.question.strip()
        if not q or len(q) > 500:
            raise HTTPException(400, "question must be 1-500 characters")
        p = out_dir(req.run) / "day1_insights.json"
        if not p.exists():
            raise HTTPException(404, "no report for this run")
        ins = json.loads(p.read_text(encoding="utf-8"))
        g = gather(q, ins, req.dataset, ds_dir(req.dataset))
        ans, provider, grounded = None, None, None
        if not req.no_llm:
            r = narrate(LLMClient(s), ANSWER_TASK, g["facts"], 120, banned=BANNED_JARGON)
            ans, provider, grounded = r.text, r.provider, r.grounded
        return {"answer": ans or fallback_answer(g), "llm": bool(ans), "llm_provider": provider if ans else None,
                "grounded": grounded, "tools": g["tools"], "evidence": g["evidence"]}

    @app.post("/api/run")
    def run(req: RunRequest):
        for d in req.datasets:
            if not _NAME.match(d):
                raise HTTPException(400, f"bad dataset name {d}")
        return submit("run", req.datasets, req.no_llm)

    @app.post("/api/upload")
    async def upload(file: UploadFile = File(...), no_llm: bool = False):
        name = Path(file.filename or "upload.log").name
        suffixes = {x.lower() for x in Path(name).suffixes}
        if not suffixes & ALLOWED_SUFFIXES:
            raise HTTPException(400, f"unsupported file type; allowed: {sorted(ALLOWED_SUFFIXES)}")
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", name)[:80]
        jid = uuid.uuid4().hex[:12]
        dest_dir = Path(s.logpulse_data_dir) / "uploads"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / f"upload_{jid}_{safe}"
        limit = s.logpulse_max_upload_mb * 1024 * 1024
        size = 0
        with dest.open("wb") as f:  # stream to disk in 1 MB chunks; never hold the file in RAM
            while chunk := await file.read(1 << 20):
                size += len(chunk)
                if size > limit:
                    f.close()
                    dest.unlink(missing_ok=True)
                    raise HTTPException(413, f"file larger than {s.logpulse_max_upload_mb} MB")
                f.write(chunk)
        job = submit("upload", [str(dest)], no_llm, job_id=jid)
        job["bytes"] = size
        return job

    @app.get("/api/jobs")
    def list_jobs():
        return sorted(jobs.values(), key=lambda j: j["created_at"], reverse=True)

    @app.get("/api/jobs/{jid}")
    def get_job(jid: str):
        if jid not in jobs:
            raise HTTPException(404, "unknown job")
        return jobs[jid]

    @app.middleware("http")
    async def revalidate_dashboard(request, call_next):
        # the browser must re-check the dashboard files, so a changed dashboard shows up on a normal reload
        resp = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static"):
            resp.headers["Cache-Control"] = "no-cache"
        return resp

    @app.get("/")
    def index():
        return FileResponse(WEB_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
    return app


app = create_app()
