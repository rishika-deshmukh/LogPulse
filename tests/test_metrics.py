"""M3 tests: every metric is checked against an independent count straight from the raw sample files."""
import json
import re
from pathlib import Path

import pandas as pd
import pytest

from logpulse import metrics as M
from logpulse.explore import explore_dataset
from logpulse.storage import build_dataset

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / "data" / "samples"
OS_FILES = [S / "openstack_normal_sample.log", S / "openstack_abnormal_sample.log"]


def raw_lines(*files: Path) -> list[str]:
    out = []
    for f in files:
        out += f.read_bytes().decode("utf-8", "replace").split("\n")
    return [l for l in out if l.strip()]


@pytest.fixture(scope="module")
def os_ds(tmp_path_factory):
    out = tmp_path_factory.mktemp("p")
    build_dataset(OS_FILES, dataset="openstack", processed_dir=out)
    return out / "openstack"


@pytest.fixture(scope="module")
def bgl_ds(tmp_path_factory):
    out = tmp_path_factory.mktemp("p")
    build_dataset(S / "bgl_sample.log", dataset="bgl", processed_dir=out)
    return out / "bgl"


@pytest.fixture(scope="module")
def os_win(os_ds):
    return M.window_metrics(os_ds)


@pytest.fixture(scope="module")
def bgl_win(bgl_ds):
    return M.window_metrics(bgl_ds)


def test_default_windows(os_ds, bgl_ds):
    assert M.choose_window(os_ds) == 60
    assert M.choose_window(bgl_ds) == 300


def test_window_totals_match_raw_line_counts(os_win, bgl_win):
    assert os_win["log_count"].sum() == len(raw_lines(*OS_FILES)) == 10400
    assert bgl_win["log_count"].sum() == len(raw_lines(S / "bgl_sample.log")) == 10000


def test_openstack_warn_and_error_counts(os_win):
    lines = raw_lines(*OS_FILES)
    warn = sum(1 for l in lines if l.split(" ")[4] == "WARNING")
    err = sum(1 for l in lines if l.split(" ")[4] in ("ERROR", "CRITICAL"))
    assert os_win["warn_count"].sum() == warn == 163
    assert os_win["error_count"].sum() == err == 0  # the labelled-abnormal run has no ERROR lines at all


def test_bgl_error_and_label_counts(bgl_win):
    lines = raw_lines(S / "bgl_sample.log")
    err = sum(1 for l in lines if l.split(" ")[8] in ("ERROR", "FATAL", "SEVERE", "FAILURE"))
    alerts = sum(1 for l in lines if not l.startswith("- "))
    assert bgl_win["error_count"].sum() == err
    assert bgl_win["label_anomalous_count"].sum() == alerts == 2121


def test_bgl_restart_events_match_grep(bgl_ds):
    lines = raw_lines(S / "bgl_sample.log")
    rx = re.compile(M.EVENT_PATTERNS[M.KeyEventType.RESTART], re.I)
    expected = sum(1 for l in lines if rx.search(l.split(" ", 9)[9] if len(l.split(" ")) > 9 else ""))
    assert M.key_event_totals(bgl_ds)["restart"] == expected == 3


def test_openstack_failure_events(os_ds):
    lines = raw_lines(*OS_FILES)
    assert M.key_event_totals(os_ds)["failure"] == sum("No instances found for any event" in l for l in lines) == 110


def test_openstack_anomalous_entity_lines(os_win):
    ids = (S / "openstack_anomaly_labels.txt").read_text().split()
    pat = re.compile(r"(?:\[instance: |instance[: ]+|/servers/)(" + "|".join(ids) + ")")
    expected = sum(1 for l in raw_lines(*OS_FILES) if pat.search(l))
    assert os_win["label_anomalous_count"].sum() == expected


def test_p95_latency_matches_numpy(os_ds, os_win):
    lines = raw_lines(*OS_FILES)
    w = 60
    by_w: dict[float, list[float]] = {}
    for l in lines:
        m = re.search(r"\btime: ([0-9.]+)", l)
        if not m:
            continue
        p = l.split(" ")
        ts = pd.Timestamp(f"{p[1]} {p[2]}", tz="UTC").timestamp()
        by_w.setdefault((ts // w) * w, []).append(float(m.group(1)) * 1000)
    first = min(by_w)
    import numpy as np
    exp = float(np.percentile(by_w[first], 95))
    got = os_win.loc[os_win["window_start"] == pd.Timestamp(first, unit="s", tz="UTC"), "p95_latency_ms"].iloc[0]
    assert got == pytest.approx(exp, rel=1e-9)


def test_operation_durations_separate_labelled_vms(os_ds):
    d = {(x["op"], x["label"]): x for x in M.operation_durations(os_ds)}
    assert d[("spawn", "anomalous")]["count"] == 4
    assert d[("spawn", "anomalous")]["median_s"] > d[("spawn", "normal")]["max_s"]


def test_slow_operations_include_all_anomalous_spawns(os_ds):
    from logpulse.storage import connect

    con = connect(os_ds)
    th = M.thresholds(os_ds)
    rows = con.execute(f"WITH e AS ({M._enriched_sql(th['slow_latency_ms'])}) "
                       "SELECT count(*) FROM e WHERE is_slow_op AND op='spawn' AND label='anomalous'").fetchone()
    con.close()
    assert rows[0] == 4


def test_js_divergence_bounds(os_win, bgl_win):
    for w in (os_win, bgl_win):
        js = w["js_divergence"].dropna()
        assert len(js) and js.between(0, 1).all()
        assert w.loc[w["log_count"] < M.JS_MIN_LINES, "js_divergence"].isna().all()
    assert os_win["js_divergence"].max() < 0.2  # stable OpenStack template mix


def test_baselines_shape(os_win):
    b = M.baselines(os_win)
    assert b["windows"] == len(os_win)
    assert set(b["error_rate"]) == {"mean", "std", "median", "mad", "p95", "max"}


def test_key_events_cite_real_lines(bgl_ds):
    ev = [e for e in M.key_events(bgl_ds) if e.event_type.value == "error"]
    assert ev and ev[0].count == 2040
    raw = (S / ev[0].first_source_file).read_text(encoding="utf-8").splitlines()[ev[0].first_line_no - 1]
    assert "failed to read message prefix" in raw


def test_explore_writes_report(os_ds, tmp_path):
    rep = explore_dataset(os_ds, out_dir=tmp_path)
    saved = json.loads((tmp_path / "openstack.json").read_text())
    assert saved["profile"]["total_lines"] == 10400
    assert saved["key_event_totals"]["warning"] == 163
    assert "nova-api" in saved["baseline_by_service"]
    assert (os_ds / "windows_60s.parquet").exists()
    assert rep["labels"]["anomalous"]["entities"] == 4


def test_ssh_client_disconnect_is_not_a_restart():
    import re

    from logpulse.metrics import EVENT_PATTERNS
    from logpulse.models import KeyEventType

    rx = re.compile("(?i)" + EVENT_PATTERNS[KeyEventType.RESTART])
    assert not rx.search("Received disconnect from 1.2.3.4: 11: Normal Shutdown, Thank you for playing [preauth]")
    assert rx.search("System is shutting down") and rx.search("node restarted") and rx.search("shutdown -r now")
