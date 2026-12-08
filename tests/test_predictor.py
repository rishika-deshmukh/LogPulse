"""M8: predictor building blocks (offline, synthetic) - no leakage, honest baselines, gated time-to-failure."""
import numpy as np
import pandas as pd

from logpulse.evaluate import _shift_chance, _warned
from logpulse.predictor import features, incident_score, risk_levels, target, ttf_estimate

STEP = 300


def _grid(n=400, alerts=()):
    t = np.arange(n) * STEP + 1_000_000
    g = pd.DataFrame({"log_count": np.ones(n) * 10, "error_count": np.zeros(n), "label_anomalous_count": np.zeros(n)},
                     index=pd.Index(t, name="t"))
    for i in alerts:
        g.iloc[i, g.columns.get_loc("label_anomalous_count")] = 1
    return g


def test_target_looks_only_forward_within_horizon():
    g = _grid()
    onset = float(g.index[100])
    y = target(g, np.array([onset]), STEP, horizon_min=60)
    hot = np.flatnonzero(y.to_numpy())
    # slots whose END is 5..60 min before the onset (a slot ending exactly at the onset is not 'early')
    assert list(hot) == list(range(87, 99))


def test_features_are_past_only():
    g = _grid()
    f1 = features(g, STEP)
    g2 = g.copy()
    g2.iloc[300:, g2.columns.get_loc("error_count")] = 999  # change the future only
    f2 = features(g2, STEP)
    pd.testing.assert_frame_equal(f1.iloc[:300], f2.iloc[:300])


def test_alert_history_features():
    f = features(_grid(alerts=[10]), STEP)
    assert f["min_since_alert"].iloc[10] == 0 and f["min_since_alert"].iloc[12] == 10
    assert f["min_since_alert"].iloc[5] == 1e5


def test_risk_levels_use_only_the_past():
    p = np.r_[np.zeros(600), np.linspace(0, 1, 600)]
    lv, qm, _ = risk_levels(p, STEP)
    lv2, qm2, _ = risk_levels(np.r_[p[:900], np.ones(300)], STEP)
    assert (qm[:900] == qm2[:900]).all() and (lv[:900] == lv2[:900]).all()


def test_shift_chance_respects_clustering():
    on = np.arange(10) * 86400.0
    scattered = np.arange(0, 10 * 86400, 86400 / 10) + 3600 * 3
    clustered = np.sort(np.r_[np.arange(100) * 60.0 + 5 * 86400])
    c1 = _shift_chance(scattered, on, 0, 10 * 86400)
    c2 = _shift_chance(clustered, on, 0, 10 * 86400)
    assert c2 < c1  # same number of alarms, but bunched alarms cover less time


def test_incident_score_counts_early_warnings_only_before_onset():
    on = np.array([10_000.0, 50_000.0])
    alarms = np.array([9_000.0, 50_100.0])  # first is 1000 s before; second is after onset
    s = incident_score(alarms, on, 0, 100_000)
    assert s["warned_early"] == 1 and s["median_lead_min"] == round(1000 / 60, 1)
    assert _warned(np.sort(alarms), on) == 1


def test_ttf_is_gated_on_a_clean_rising_trend():
    rising = np.r_[np.zeros(20), np.arange(12) * 10.0]
    est = ttf_estimate(rising, STEP, level=500)
    assert est["ttf_min"] is not None and est["r2"] >= 0.6
    noisy = np.random.default_rng(0).normal(50, 30, 40).clip(0)
    assert ttf_estimate(noisy, STEP, level=500)["ttf_min"] is None
    assert ttf_estimate(np.r_[np.arange(12) * 10.0][::-1], STEP, level=500)["why"] == "trouble is not rising"
