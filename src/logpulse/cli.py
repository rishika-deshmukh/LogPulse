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
def datasets():
    """List parsed datasets."""
    from .storage import list_datasets

    for d in list_datasets(_processed()):
        console.print(d)


if __name__ == "__main__":
    app()
