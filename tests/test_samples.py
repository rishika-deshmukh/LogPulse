import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data" / "samples"


def _manifest() -> dict:
    return json.loads((SAMPLES / "manifest.json").read_text())


def test_sample_files_present_and_small():
    m = _manifest()
    total = 0
    for name in m["files"]:
        p = SAMPLES / name
        assert p.exists(), name
        total += p.stat().st_size
    assert total < 8_000_000


def test_line_counts_match_manifest():
    m = _manifest()
    for name, meta in m["files"].items():
        with (SAMPLES / name).open("rb") as f:
            n = sum(1 for _ in f)
        expected = meta.get("lines")
        assert abs(n - expected) <= 1, (name, n, expected)


def test_openstack_abnormal_sample_has_all_labelled_instances():
    labels = (SAMPLES / "openstack_anomaly_labels.txt").read_text().split()
    assert len(labels) == 4
    text = (SAMPLES / "openstack_abnormal_sample.log").read_text(encoding="utf-8", errors="replace")
    for vm in labels:
        assert vm in text
    normal = (SAMPLES / "openstack_normal_sample.log").read_text(encoding="utf-8", errors="replace")
    assert not any(vm in normal for vm in labels)


def test_bgl_sample_has_normal_and_alert_lines():
    alerts = normal = 0
    with (SAMPLES / "bgl_sample.log").open("rb") as f:
        for line in f:
            if line.startswith(b"- "):
                normal += 1
            else:
                alerts += 1
    meta = _manifest()["files"]["bgl_sample.log"]
    assert alerts == meta["alert_lines"]
    assert normal > alerts > 0
