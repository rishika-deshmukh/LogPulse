import io
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import download_loghub as dl  # noqa: E402


def test_registry_has_core_datasets():
    for ds in ("openstack", "bgl", "hdfs"):
        name, md5, size = dl.DATASETS[ds]
        assert len(md5) == 32 and size > 0


def test_extract_zip_and_rejects_traversal(tmp_path: Path):
    good = tmp_path / "g.zip"
    with zipfile.ZipFile(good, "w") as z:
        z.writestr("BGL.log", "line\n")
    dl.extract(good, tmp_path / "out")
    assert (tmp_path / "out" / "BGL.log").read_text() == "line\n"

    bad = tmp_path / "b.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("../evil.txt", "x")
    with pytest.raises(RuntimeError):
        dl.extract(bad, tmp_path / "out2")


def test_extract_targz(tmp_path: Path):
    arc = tmp_path / "a.tar.gz"
    with tarfile.open(arc, "w:gz") as t:
        data = b"hello\n"
        info = tarfile.TarInfo("x/a.log")
        info.size = len(data)
        t.addfile(info, io.BytesIO(data))
    dl.extract(arc, tmp_path / "o")
    assert (tmp_path / "o" / "x" / "a.log").read_bytes() == b"hello\n"
