import gzip
import json
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from logpulse.ingestion import detect_format, discover_files, iter_entries, iter_lines
from logpulse.models import LogFormat
from logpulse.storage import build_dataset, get_lines, load_profile, query

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / "data" / "samples"


@pytest.mark.parametrize("name,fmt", [
    ("openstack_normal_sample.log", LogFormat.OPENSTACK),
    ("openstack_abnormal_sample.log", LogFormat.OPENSTACK),
    ("bgl_sample.log", LogFormat.BGL),
    ("hdfs_2k.log", LogFormat.HDFS),
    ("openssh_2k.log", LogFormat.OPENSSH),
    ("spark_2k.log", LogFormat.SPARK),
])
def test_detect_format_samples(name, fmt):
    assert detect_format(S / name) == fmt


def test_detect_jsonl_csv_generic(tmp_path):
    j = tmp_path / "a.jsonl"
    j.write_text('{"ts": "2024-01-01T00:00:00Z", "level": "error", "message": "boom"}\n')
    c = tmp_path / "a.csv"
    c.write_text("timestamp,level,message\n2024-01-01 00:00:00,INFO,hi\n")
    g = tmp_path / "a.log"
    g.write_text("2024-01-01 00:00:00,123 ERROR [main] something broke\n")
    assert detect_format(j) == LogFormat.JSONL
    assert detect_format(c) == LogFormat.CSV
    assert detect_format(g) == LogFormat.GENERIC


def test_gzip_streaming_keeps_line_numbers(tmp_path):
    p = tmp_path / "x.log.gz"
    with gzip.open(p, "wb") as f:
        f.write(b"a\r\nb\rx\nc\n")
    assert list(iter_lines(p)) == [(1, "a"), (2, "b\rx"), (3, "c")]


def test_discover_orders_normal_before_abnormal():
    files = discover_files(S)
    names = [f.name for f in files]
    assert "openstack_anomaly_labels.txt" not in names
    assert names.index("openstack_normal_sample.log") < names.index("openstack_abnormal_sample.log")


@pytest.fixture(scope="module")
def openstack_ds(tmp_path_factory):
    out = tmp_path_factory.mktemp("proc")
    build_dataset([S / "openstack_normal_sample.log", S / "openstack_abnormal_sample.log"],
                  dataset="openstack", processed_dir=out, chunk_lines=3000)
    return out / "openstack"


@pytest.fixture(scope="module")
def bgl_ds(tmp_path_factory):
    out = tmp_path_factory.mktemp("proc")
    build_dataset(S / "bgl_sample.log", dataset="bgl", processed_dir=out)
    return out / "bgl"


def test_openstack_fields_first_line(openstack_ds):
    r = query(openstack_ds, "SELECT * FROM records WHERE source_file='openstack_normal_sample.log' AND line_no=1")[0]
    assert r["ts"] == datetime(2017, 5, 16, 0, 0, 0, 8000, tzinfo=timezone.utc)
    assert r["service"] == "nova-api"
    assert r["component"] == "nova.osapi_compute.wsgi.server"
    assert r["request_id"] == "req-38101a0b-2096-447d-96ea-a692162415ae"
    assert r["status_code"] == 200
    assert r["latency_ms"] == pytest.approx(247.7829)
    assert r["level"] == "INFO"
    assert r["parsed"] is True


def test_openstack_instance_entity_label_and_duration(openstack_ds):
    rows = query(openstack_ds, "SELECT * FROM records WHERE entity_id='544fd51c-4edc-4780-baae-ba1d80a0acfc' "
                               "AND message LIKE '%seconds to spawn%'")
    assert len(rows) == 1
    r = rows[0]
    assert r["entity_type"] == "instance"
    assert r["label"] == "anomalous"
    assert r["duration_ms"] == pytest.approx(41810.0)
    # raw line at that line number in the file is exactly what we stored
    raw_file_line = (S / r["source_file"]).read_text(encoding="utf-8").splitlines()[r["line_no"] - 1]
    assert raw_file_line == r["raw"]


def test_openstack_profile(openstack_ds):
    p = load_profile(openstack_ds)
    assert p.total_lines == 10400 and p.unparsed_lines == 0
    assert p.labelled_anomalous == 4
    assert {"nova-api", "nova-compute"} <= set(p.services)
    assert p.template_count > 10


def test_parquet_has_multiple_row_groups(openstack_ds):
    f = openstack_ds / "records" / "openstack_abnormal_sample.parquet"
    assert pq.ParquetFile(f).num_row_groups == 3  # 6400 lines / 3000 per chunk


def test_bgl_labels_and_timestamps(bgl_ds):
    p = load_profile(bgl_ds)
    assert p.labelled_anomalous == 2121  # matches manifest alert_lines
    r = query(bgl_ds, "SELECT * FROM records WHERE label='KERNDTLB' ORDER BY line_no LIMIT 1")[0]
    assert r["level"] == "FATAL" and r["message"] == "data TLB error interrupt"
    assert r["entity_type"] == "node" and r["host"].startswith("R")
    assert r["ts"].year == 2005


def test_get_lines_evidence(bgl_ds):
    rows = get_lines(bgl_ds, "bgl_sample.log", [1, 5])
    text = (S / "bgl_sample.log").read_text(encoding="utf-8").splitlines()
    assert [r["raw"] for r in rows] == [text[0], text[4]]


def test_hdfs_openssh_spark_entities(tmp_path):
    for name, ds in [("hdfs_2k.log", "hdfs"), ("openssh_2k.log", "ssh"), ("spark_2k.log", "spark")]:
        build_dataset(S / name, dataset=ds, processed_dir=tmp_path)
    assert query(tmp_path / "hdfs", "SELECT count(*) n FROM records WHERE entity_type='block'")[0]["n"] > 1500
    r = query(tmp_path / "ssh", "SELECT level, entity_id FROM records WHERE message LIKE 'Failed password%' LIMIT 1")[0]
    assert r["level"] == "ERROR" and r["entity_id"].count(".") == 3
    assert load_profile(tmp_path / "spark").levels == {"INFO": 2000}


def test_novel_template_after_warmup(tmp_path):
    lines = [f"2024-01-01 00:00:{i % 60:02d} INFO [svc] request {i} handled ok" for i in range(50)]
    lines.append("2024-01-01 00:01:00 ERROR [svc] disk quota exceeded on volume vol9")
    p = tmp_path / "app.log"
    p.write_text("\n".join(lines) + "\n")
    build_dataset(p, dataset="app", processed_dir=tmp_path, warmup_lines=20)
    rows = query(tmp_path / "app", "SELECT line_no, level FROM records WHERE is_novel_template")
    assert rows == [{"line_no": 51, "level": "ERROR"}]


def test_jsonl_and_csv_fields(tmp_path):
    j = tmp_path / "e.jsonl"
    j.write_text("\n".join(json.dumps({"timestamp": f"2024-01-01T00:00:0{i}Z", "level": "warning",
                                       "service": "api", "latency_ms": 100 + i, "message": f"slow {i}"})
                           for i in range(5)) + "\n")
    build_dataset(j, dataset="j", processed_dir=tmp_path)
    r = query(tmp_path / "j", "SELECT * FROM records ORDER BY line_no LIMIT 1")[0]
    assert (r["level"], r["service"], r["latency_ms"]) == ("WARN", "api", 100.0)
    c = tmp_path / "e.csv"
    c.write_text("time,severity,component,msg\n2024-01-01 00:00:00,ERROR,db,connection refused\n")
    build_dataset(c, dataset="c", processed_dir=tmp_path)
    r = query(tmp_path / "c", "SELECT * FROM records")[0]
    assert (r["line_no"], r["level"], r["service"]) == (2, "ERROR", "db")


def test_mixed_format_directory_rejected(tmp_path):
    with pytest.raises(ValueError):
        build_dataset([S / "bgl_sample.log", S / "hdfs_2k.log"], dataset="mix", processed_dir=tmp_path)


def test_iter_entries_skips_blank(tmp_path):
    p = tmp_path / "b.log"
    p.write_text("x\n\ny\n")
    assert [e.line_no for e in iter_entries(p)] == [1, 3]


def test_syslog_year_rolls_over_new_year(tmp_path):
    from logpulse.storage import build_dataset, query

    f = tmp_path / "ssh.log"
    f.write_text("Dec 31 23:59:58 h sshd[1]: Invalid user a from 1.2.3.4\n"
                 "Jan  1 00:00:02 h sshd[2]: Invalid user b from 1.2.3.4\n")
    build_dataset(f, dataset="ssh", processed_dir=tmp_path / "p")
    rows = query(tmp_path / "p" / "ssh", "SELECT line_no, ts_epoch FROM records ORDER BY line_no")
    assert rows[1]["ts_epoch"] - rows[0]["ts_epoch"] == 4  # 4 seconds later, not 364 days earlier
