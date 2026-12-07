"""M7: correlation, evidence graph and skeptic ranking on hand-built inputs (deterministic, offline)."""
from types import SimpleNamespace

import pandas as pd

from logpulse.correlator import _analyse, global_graph, incidents_from_windows


def _row(node, b, n, t, novel=False, labelled=0, ents=(), per_bin=0.1):
    return {"incident": 0, "node": node, "b": b, "n": n, "novel": novel, "labelled": labelled, "first_t": t,
            "line_no": 100 + b, "source_file": "x.log", "raw": f"{node} line {b}", "ts": pd.Timestamp(t, unit="s", tz="UTC"),
            "template_id": 1, "service": node, "entities": list(ents), "per_bin": per_bin}


INC = SimpleNamespace(incident=0, t0=1000.0, t1=1600.0, windows=2, peak=3.0)


def test_cascade_ranks_first_mover_and_explains_runner_up():
    g = pd.DataFrame([
        _row("DB", 0, 2, 900),                       # below its threshold: background, not onset
        _row("DB", 1, 40, 960, novel=True, ents=["n1"]),
        _row("API", 3, 30, 1080, ents=["n1"]),
        _row("WEB", 4, 12, 1150),
    ])
    inc = _analyse(INC, g, "demo", "service", labelled_data=False)
    assert [h.component for h in inc.hypotheses][0] == "DB"
    assert inc.involved == ["DB", "API", "WEB"]
    top, ru = inc.hypotheses[0], inc.hypotheses[1]
    assert top.score_parts["precedence"] == 1.0 and top.score_parts["reach"] == 1.0
    assert set(top.downstream) == {"API", "WEB"} and top.supporting[0].line_no == 101
    assert ru.component in inc.skeptic and "after DB" in inc.skeptic
    kinds = {(e.source, e.target): e.kind for e in inc.edges}
    assert kinds[("DB", "API")] == "observed" and kinds[("DB", "WEB")] == "temporal"
    assert inc.confidence in ("strong", "moderate")
    assert [t.component for t in inc.timeline] == ["DB", "API", "WEB"]


def test_tie_is_weak_and_says_so():
    g = pd.DataFrame([_row("A", 2, 20, 1010), _row("B", 2, 20, 1011)])
    inc = _analyse(INC, g, "demo", "service", labelled_data=False)
    assert inc.confidence == "weak" and "same instant" in inc.skeptic and not inc.edges


def test_single_node_is_weak_by_default():
    inc = _analyse(INC, pd.DataFrame([_row("A", 1, 50, 1000)]), "demo", "component", labelled_data=False)
    assert inc.confidence == "weak" and "nothing to compare" in inc.skeptic


def test_chronic_noise_is_not_an_onset():
    # node C is always this noisy (per_bin 20): 30 lines is not elevated -> excluded
    g = pd.DataFrame([_row("A", 1, 30, 1000), _row("C", 0, 30, 900, per_bin=20.0)])
    inc = _analyse(INC, g, "demo", "service", labelled_data=False)
    assert inc.involved == ["A"]


def test_entities_get_no_causal_arrows():
    g = pd.DataFrame([_row("1.2.3.4", 0, 50, 950), _row("5.6.7.8", 2, 80, 1030)])
    inc = _analyse(INC, g, "demo", "entity", labelled_data=False)
    assert not inc.edges and inc.hypotheses[0].component == "5.6.7.8" and "One source does not cause" in inc.skeptic


def test_labels_mark_confirmed_edges_and_proxy():
    g = pd.DataFrame([_row("A", 1, 30, 1000), _row("B", 3, 30, 1100, labelled=5)])
    inc = _analyse(INC, g, "demo", "service", labelled_data=True)
    assert inc.edges[0].kind == "confirmed" and inc.label_confirmed is False
    assert "none of its lines are ground-truth alerts" in inc.hypotheses[0].reasons_against


def test_global_graph_infers_recurring_direction():
    incs = []
    for k in range(4):
        g = pd.DataFrame([_row("A", 1, 30, 1000), _row("B", 3, 30, 1100)])
        incs.append(_analyse(INC, g, "demo", "service", labelled_data=False))
    g = pd.DataFrame([_row("B", 1, 30, 1000), _row("A", 3, 30, 1100)])
    incs.append(_analyse(INC, g, "demo", "service", labelled_data=False))
    edges = {(e.source, e.target): e for e in global_graph(incs)}
    assert edges[("A", "B")].kind == "inferred" and edges[("A", "B")].incidents == 4
    assert edges[("A", "B")].consistency == 0.8 and ("B", "A") not in edges  # single reverse sighting dropped


def test_incidents_merge_adjacent_windows():
    t = pd.to_datetime([0, 60, 120, 600], unit="s", utc=True)
    w = pd.DataFrame({"window_start": t, "window_end": t + pd.Timedelta(seconds=60),
                      "hybrid_score": [1, 2, 3, 4], "real_flag": [True, False, True, True]})
    res = SimpleNamespace(windows=w, window_s=60)
    inc = incidents_from_windows(res)
    assert list(inc["windows"]) == [2, 1] and list(inc["peak"]) == [3, 4]
