"""LogPulse CLI (Typer). Commands are added milestone by milestone."""
from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from .config import get_settings

app = typer.Typer(add_completion=False, help="LogPulse - Predictive Incident Intelligence")
console = Console()


def _processed() -> Path:
    return get_settings().processed_dir


@app.command()
def parse(
    target: Path = typer.Argument(..., help="log file or directory"),
    dataset: str = typer.Option(None, "--dataset", "-d", help="dataset name (default: file/dir name)"),
    max_lines: int = typer.Option(None, help="stop after N lines"),
):
    """Stream-parse logs into Parquet (data/processed/<dataset>)."""
    from .storage import build_dataset

    s = get_settings()
    prof = build_dataset(target, dataset=dataset, processed_dir=s.processed_dir,
                         chunk_lines=s.logpulse_chunk_lines, max_lines=max_lines)
    console.print(f"[green]parsed[/] {prof.dataset}: {prof.total_lines:,} lines, "
                  f"{prof.unparsed_lines} unparsed, {prof.template_count} templates in {prof.parse_seconds}s")


@app.command()
def explore(dataset: str = typer.Argument(..., help="dataset name under data/processed"),
            window: int = typer.Option(None, help="window size in seconds (default: per format)")):
    """Profile a parsed dataset: services, levels, key events, baselines, top templates."""
    from .explore import explore_dataset

    ds_dir = _processed() / dataset
    if not (ds_dir / "profile.json").exists():
        raise typer.BadParameter(f"{dataset} not parsed yet; run `logpulse parse` first")
    rep = explore_dataset(ds_dir, out_dir=get_settings().logpulse_output_dir / "explore", window_s=window)
    p = rep["profile"]
    console.rule(f"[bold]{rep['dataset']}[/] ({p['log_format']})")
    console.print(f"lines {p['total_lines']:,} | unparsed {p['unparsed_lines']} | templates {p['template_count']} | "
                  f"entities {p['entity_count']:,} | {p['time_start']} -> {p['time_end']}")
    console.print(f"window {rep['window_seconds']}s, non-empty windows {rep['non_empty_windows']:,}")
    console.print(f"levels: {p['levels']}")
    console.print(f"key events: {rep['key_event_totals']}")
    if p.get("labelled_anomalous") is not None:
        console.print(escape(f"ground truth: {rep['labels']}"))
    t = Table("id", "count", "template", title="top templates")
    for x in rep["top_templates"][:10]:
        t.add_row(str(x["template_id"]), f"{x['count']:,}", escape(x["template"][:90]))
    console.print(t)
    b = rep["baseline"]
    t = Table("metric", "median", "p95", "max", title=f"baseline per {rep['window_seconds']}s window")
    for k in ("log_count", "error_rate", "warn_rate", "p95_latency_ms", "js_divergence"):
        if k in b:
            t.add_row(k, f"{b[k]['median']:.4g}", f"{b[k]['p95']:.4g}", f"{b[k]['max']:.4g}")
    console.print(t)
    if rep["operation_durations"]:
        t = Table("op", "label", "n", "median s", "max s", title="operation durations")
        for d in rep["operation_durations"]:
            t.add_row(d["op"], d["label"], str(d["count"]), str(d["median_s"]), str(d["max_s"]))
        console.print(t)
    console.print(f"saved outputs/explore/{rep['dataset']}.json")


@app.command()
def detect(dataset: str = typer.Argument(..., help="dataset name under data/processed"),
           window: int = typer.Option(None, help="window size in seconds (default: per format)")):
    """Run the hybrid anomaly detectors, validate against ground truth (if any), save results."""
    import json

    from .anomaly import DetectorConfig, detect as run_detect, save
    from .evaluate import evaluate, score_table

    ds_dir = _processed() / dataset
    if not (ds_dir / "profile.json").exists():
        raise typer.BadParameter(f"{dataset} not parsed yet; run `logpulse parse` first")
    res = run_detect(ds_dir, DetectorConfig(window_s=window))
    save(res, ds_dir)
    ev = evaluate(ds_dir, res)
    w = res.windows
    real = [a for a in res.anomalies if a.classification == "REAL_ANOMALY"]
    console.rule(f"[bold]{dataset}[/] anomalies")
    console.print(f"{len(w):,} windows of {res.window_s}s | flagged {int(w['candidate'].sum())} | "
                  f"real {int(w['real_flag'].sum())} | benign spikes {int((w['classification'] == 'BENIGN_TRAFFIC_SPIKE').sum())}"
                  f" | entity anomalies {sum(a.detector == 'entity_profile' for a in res.anomalies)}")
    t = Table("severity", "window / entity", "summary", title="top anomalies")
    for a in sorted(real, key=lambda a: -a.score)[:10]:
        t.add_row(a.severity, a.entity_ids[0][:13] if a.entity_ids else a.window_start.strftime("%Y-%m-%d %H:%M"),
                  escape(a.summary[:100]))
    console.print(t)
    for key in ("window_scores", "entity_scores"):
        if ev[key]:
            df = score_table(ev[key])
            cols = ["detector", "precision", "recall", "f1", "tp", "fp", "fn"]
            if key == "window_scores":
                cols += ["false_alarms_per_day", "incidents_detected", "incidents_total",
                         "incidents_warned_early", "early_warnings_expected_by_chance", "median_lead_time_min"]
            t = Table(*cols, title=f"validation ({key.split('_')[0]} level, held-out data)")
            for _, r in df[cols].iterrows():
                t.add_row(*[str(r[c]) for c in cols])
            console.print(t)
    out = get_settings().logpulse_output_dir / "detect"
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": dataset, "window_s": res.window_s, "train_end": str(res.train_end),
        "window_scores": [s.model_dump() for s in ev["window_scores"]],
        "entity_scores": [s.model_dump() for s in ev["entity_scores"]],
        "early_warnings": [json.loads(x.model_dump_json()) for x in ev["early_warnings"]],
        "anomaly_count": len(res.anomalies), "real_anomaly_count": len(real),
    }
    (out / f"{dataset}.json").write_text(json.dumps(payload, indent=2, default=str))
    console.print(f"saved {ds_dir / 'anomalies.json'} and {out / (dataset + '.json')}")


@app.command()
def datasets():
    """List parsed datasets."""
    from .storage import list_datasets

    for d in list_datasets(_processed()):
        console.print(d)


@app.command()
def download(datasets: list[str] = typer.Argument(None, help="openstack bgl hdfs hadoop ssh spark (default: openstack bgl)"),
             keep_archive: bool = typer.Option(False, help="keep the downloaded archive")):
    """Download + verify (md5) + extract Loghub datasets into data/raw."""
    import importlib.util

    script = Path(__file__).resolve().parents[2] / "scripts" / "download_loghub.py"
    spec = importlib.util.spec_from_file_location("download_loghub", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    argv = ["--datasets", *(datasets or ["openstack", "bgl"]), "--raw-dir", str(get_settings().raw_dir)]
    raise typer.Exit(mod.main(argv + (["--keep-archive"] if keep_archive else [])))


def _print_run(ins, ctx) -> None:
    t = Table("agent", "status", "seconds", "llm", "grounded", title="agent trace")
    for tr in ctx.trace:
        sec = (tr.finished_at - tr.started_at).total_seconds() if tr.finished_at else 0
        t.add_row(tr.agent, tr.status, f"{sec:.1f}", tr.llm_provider or "-",
                  "-" if tr.grounding_passed is None else str(tr.grounding_passed))
    console.print(t)
    for tr in ctx.trace:
        if tr.status == "error":
            console.print(f"[red]{tr.agent} failed:[/] " + escape(tr.notes[0] if tr.notes else ""))
    if ins is not None:
        console.rule("summary")
        console.print(escape(ins.summary))
        if ins.narrative:
            console.print(escape(ins.narrative), style="italic")
        out = get_settings().logpulse_output_dir
        console.print(f"wrote {out / 'day1_insights.json'} and {out / 'DAY1_CHECKPOINT.md'}")


@app.command()
def run(targets: list[str] = typer.Argument(None, help="dataset names (data/raw or parsed) or log file/dir paths; "
                                                        "default: openstack bgl"),
        no_llm: bool = typer.Option(False, "--no-llm", help="deterministic text only, no API calls"),
        reparse: bool = typer.Option(False, help="re-parse even if Parquet exists"),
        max_lines: int = typer.Option(None, help="parse at most N lines per dataset"),
        narrate_top: int = typer.Option(3, help="LLM explanations for the top-N anomalies per dataset")):
    """Full Day 1 pipeline: parse -> profile -> detect -> validate -> report."""
    from .orchestrator import run_day1

    ins, ctx = run_day1(targets or ["openstack", "bgl"], no_llm=no_llm or None, reparse=reparse,
                        max_lines=max_lines, narrate_top=narrate_top)
    console.print(f"LLM: {', '.join(ctx.llm.available()) or 'off'} ({ctx.llm.calls} API calls, rest cached)")
    _print_run(ins, ctx)
    if any(tr.status == "error" for tr in ctx.trace):
        raise typer.Exit(1)


@app.command()
def report(datasets_: list[str] = typer.Argument(None, metavar="DATASETS", help="parsed dataset names (default: all)"),
           no_llm: bool = typer.Option(False, "--no-llm")):
    """Rebuild day1_insights.json + DAY1_CHECKPOINT.md from already-parsed datasets (no re-parse)."""
    from .orchestrator import run_day1
    from .storage import list_datasets

    names = datasets_ or [d for d in list_datasets(_processed()) if d in ("openstack", "bgl")] or list_datasets(_processed())
    if not names:
        raise typer.BadParameter("nothing parsed yet; run `logpulse run` or `logpulse parse` first")
    ins, ctx = run_day1(names, no_llm=no_llm or None)
    _print_run(ins, ctx)


@app.command()
def serve(host: str = typer.Option("127.0.0.1"), port: int = typer.Option(8000)):
    """Start the API + web dashboard."""
    try:
        from .api.app import app as api_app  # noqa: F401
    except ImportError:
        console.print("[yellow]API/dashboard lands in M6.[/] Use `logpulse run` and read outputs/DAY1_CHECKPOINT.md.")
        raise typer.Exit(1)
    import uvicorn

    uvicorn.run("logpulse.api.app:app", host=host, port=port)


if __name__ == "__main__":
    app()
