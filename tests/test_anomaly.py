"""M4: detectors, spike-vs-anomaly gate, evidence integrity, validation maths."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from logpulse.anomaly import DetectorConfig, detect, detect_entities, rolling_zscores
from logpulse.evaluate import _prf, evaluate, incident_onsets
from logpulse.storage import build_dataset

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / "data" / "samples"


@pytest.fixture(scope="module")
def proc(tmp_path_factory):
    out = tmp_path_factory.mktemp("p")
    build_dataset([S / "openstack_normal_sample.log", S / "openstack_abnormal_sample.log"],
                  dataset="openstack", processed_dir=out)
    build_dataset(S / "bgl_sample.log", dataset="bgl", processed_dir=out)
    build_dataset(S / "spark_2k.log", dataset="spark", processed_dir=out)
    build_dataset(S / "openssh_2k.log", dataset="ssh", processed_dir=out)
    return out


def _raw(path: Path, line_no: int) -> str:
    return path.read_bytes().decode("utf-8", "replace").split("\n")[line_no - 1].rstrip("\r")


def test_rolling_band_is_past_only():
    win = pd.DataFrame({f: [5.0] * 30 for f in
                        ["error_count", "warn_count", "failure_count", "timeout_count", "security_count",
                         "restart_count", "slow_request_count", "slow_op_count", "p95_latency_ms", "log_count"]})
    win.loc[25, "error_count"] = 60.0
    z = rolling_zscores(win, DetectorConfig(), n_roll=20)
    assert bool(z.loc[25, "band_error_count"]) is True
    assert not z.loc[:24, "band_error_count"].any()       # nothing before the spike
    # a future spike must not change earlier z-scores (no look-ahead)
    win2 = win.copy()
    win2.loc[29, "error_count"] = 999.0
    z2 = rolling_zscores(win2, DetectorConfig(), n_roll=20)
    assert z2.loc[:28, "z_error_count"].equals(z.loc[:28, "z_error_count"])


def test_band_needs_20pct_margin_and_min_count():
    vals = [100.0] * 20 + [104.0]  # std 0 -> 3*std = 0, but 20% margin -> needs > 120
    win = pd.DataFrame({f: [0.0] * 21 for f in
                        ["warn_count", "failure_count", "timeout_count", "security_count", "restart_count",
                         "slow_request_count", "slow_op_count", "p95_latency_ms", "log_count"]})
    win["error_count"] = vals
    z = rolling_zscores(win, DetectorConfig(), n_roll=20)
    assert not z["band_error_count"].any()


def test_healthy_spark_startup_has_no_real_anomalies(proc):
    res = detect(proc / "spark")
    assert not res.windows["real_flag"].any()
    assert [a for a in res.anomalies if a.classification == "REAL_ANOMALY"] == []


def test_ssh_brute_force_is_flagged_with_evidence(proc):
    res = detect(proc / "ssh")
    real = [a for a in res.anomalies if a.classification == "REAL_ANOMALY"]
    assert real
    assert any("Failed password" in e.raw or "authentication failure" in e.raw for a in real for e in a.evidence)


def test_every_evidence_line_matches_the_source_file(proc):
    for ds, files in [("bgl", [S / "bgl_sample.log"]), ("ssh", [S / "openssh_2k.log"]),
                      ("openstack", [S / "openstack_normal_sample.log", S / "openstack_abnormal_sample.log"])]:
        res = detect(proc / ds)
        by_name = {f.name: f for f in files}
        n = 0
        for a in res.anomalies:
            for e in a.evidence:
                assert _raw(by_name[e.source_file], e.line_no) == e.raw
                n += 1
        assert n > 0, ds


def test_openstack_slow_spawn_entities_detected(proc):
    ent = detect_entities(proc / "openstack")
    labelled = ent[ent["label"] == "anomalous"]
    assert len(labelled) == 4
    # the two slowest labelled VMs (41.8 s, 50.7 s spawn) must be flagged on spawn duration
    top = ent[ent["entity_id"].isin(["544fd51c-4edc-4780-baae-ba1d80a0acfc", "a445709b-6ad0-40ec-8860-bec60b6ca0c2"])]
    assert top["z_flag"].all()
    assert set(top["z_top_feature"]) == {"dur_spawn_s"}


def test_entity_thresholds_come_from_training_split_only(proc):
    ent = detect_entities(proc / "openstack")
    train = ent[ent["split"] == "train"]
    assert set(train["source_file"]) == {"openstack_normal_sample.log"}
    assert (ent.loc[ent["split"] == "test", "source_file"] == "openstack_abnormal_sample.log").all()


def test_entity_detection_is_deterministic(proc):
    a = detect_entities(proc / "openstack")[["entity_id", "z_flag", "if_flag", "score"]]
    b = detect_entities(proc / "openstack")[["entity_id", "z_flag", "if_flag", "score"]]
    pd.testing.assert_frame_equal(a, b)


def test_bgl_window_validation_runs_on_held_out_windows(proc):
    res = detect(proc / "bgl")
    ev = evaluate(proc / "bgl", res)
    scores = {s.detector: s for s in ev["window_scores"]}
    assert set(scores) == {"static_threshold", "zscore_band", "isolation_forest", "novel_template", "hybrid"}
    h = scores["hybrid"]
    assert h.tp + h.fn == int((ev["windows"].loc[ev["windows"]["window_start"] >= pd.Timestamp(res.train_end),
                                                  "label_anomalous_count"] > 0).sum())
    assert 0 <= h.precision <= 1 and 0 <= h.recall <= 1
    assert h.early_warnings_expected_by_chance is not None


def test_openstack_has_no_window_level_scores(proc):
    res = detect(proc / "openstack")
    ev = evaluate(proc / "openstack", res)
    assert ev["window_scores"] == []        # labels are per VM, not per time window
    assert {s.detector for s in ev["entity_scores"]} == {"robust_zscore", "isolation_forest", "hybrid"}


def test_incident_onsets_respect_quiet_gap(proc):
    on = incident_onsets(proc / "bgl", quiet_gap_min=60)
    assert len(on) >= 2
    assert (np.diff(on["ts_epoch"]) >= 3600).all()


def test_prf():
    assert _prf(3, 1, 1) == (0.75, 0.75, 0.75)
    assert _prf(0, 0, 0) == (0.0, 0.0, 0.0)
