"""Dataset exploration: profile + key events + baselines + trends, saved for the agents/UI.

Answers the first part of the Day 1 checkpoint: "how you explored the logs".
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import metrics as M
from .storage import connect, load_profile


def label_summary(ds_dir: str | Path) -> dict:
    con = connect(ds_dir)
    try:
        rows = con.execute("""
            SELECT coalesce(label, '(none)') AS label, count(*) AS lines, count(DISTINCT entity_id) AS entities
            FROM records GROUP BY 1 ORDER BY 2 DESC LIMIT 50""").fetchall()
    finally:
        con.close()
    return {r[0]: {"lines": r[1], "entities": r[2]} for r in rows}


def entity_summary(ds_dir: str | Path, n: int = 10) -> dict:
    con = connect(ds_dir)
    try:
        types = con.execute("""
            SELECT coalesce(entity_type,'(none)'), count(*), count(DISTINCT entity_id)
            FROM records GROUP BY 1 ORDER BY 2 DESC""").fetchall()
        busiest_err = con.execute(f"""
            SELECT entity_id, entity_type, count(*) AS lines,
                   sum((level IN ('ERROR','FATAL'))::INT) AS errors
            FROM records WHERE entity_id IS NOT NULL
            GROUP BY 1, 2 HAVING errors > 0 ORDER BY errors DESC LIMIT {n}""").fetchall()
    finally:
        con.close()
    return {
        "types": {t: {"lines": l, "distinct": d} for t, l, d in types},
        "top_error_entities": [dict(zip(["entity_id", "entity_type", "lines", "errors"], r)) for r in busiest_err],
    }


def explore_dataset(ds_dir: str | Path, out_dir: str | Path = "outputs/explore",
                    window_s: int | None = None) -> dict:
    ds_dir = Path(ds_dir)
    prof = load_profile(ds_dir)
    window_s = window_s or M.choose_window(ds_dir)
    win = M.window_metrics(ds_dir, window_s)
    win_svc = M.window_metrics(ds_dir, window_s, by_service=True)
    win.to_parquet(ds_dir / f"windows_{window_s}s.parquet", index=False)
    win_svc.to_parquet(ds_dir / f"windows_{window_s}s_by_service.parquet", index=False)

    busiest = win.sort_values("log_count", ascending=False).head(5)
    worst_err = win.sort_values("error_count", ascending=False).head(5)

    def _w(df: pd.DataFrame, cols: list[str]) -> list[dict]:
        out = []
        for _, r in df.iterrows():
            d = {"window_start": r["window_start"].isoformat()}
            d.update({c: (None if pd.isna(r[c]) else (round(float(r[c]), 4) if isinstance(r[c], float) else int(r[c])))
                      for c in cols})
            out.append(d)
        return out

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": prof.dataset,
        "profile": json.loads(prof.model_dump_json()),
        "window_seconds": window_s,
        "non_empty_windows": int(len(win)),
        "thresholds": M.thresholds(ds_dir),
        "key_event_totals": M.key_event_totals(ds_dir),
        "key_events": [json.loads(e.model_dump_json()) for e in M.key_events(ds_dir)],
        "top_templates": [json.loads(t.model_dump_json()) for t in M.top_templates(ds_dir)],
        "rare_error_templates": [json.loads(t.model_dump_json()) for t in M.rare_error_templates(ds_dir)],
        "operation_durations": M.operation_durations(ds_dir),
        "baseline": M.baselines(win),
        "baseline_by_service": M.baselines(win_svc, by="service"),
        "labels": label_summary(ds_dir),
        "entities": entity_summary(ds_dir),
        "busiest_windows": _w(busiest, ["log_count", "error_count", "error_rate", "label_anomalous_count"]),
        "highest_error_windows": _w(worst_err, ["log_count", "error_count", "error_rate", "label_anomalous_count"]),
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{prof.dataset}.json").write_text(json.dumps(report, indent=2, default=str))
    return report
