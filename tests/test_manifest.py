import importlib.util
import zipfile
from pathlib import Path

from idsbase.data.manifest import manifest_hash, verify_manifest, write_manifest


def _make(raw: Path) -> None:
    (raw / "sub").mkdir(parents=True)
    (raw / "a.csv").write_text("x,y\n1,2\n", encoding="utf-8")
    (raw / "sub" / "b.csv").write_text("x,y\n3,4\n", encoding="utf-8")


def _load_download():
    path = Path(__file__).resolve().parents[1] / "scripts" / "download.py"
    spec = importlib.util.spec_from_file_location("download_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_manifest_roundtrip(tmp_path):
    _make(tmp_path)
    manifest = write_manifest(tmp_path)
    assert set(manifest) == {"a.csv", "sub/b.csv"}
    assert (tmp_path / "manifest.json").exists()
    assert verify_manifest(tmp_path) == []


def test_detects_modified_file(tmp_path):
    _make(tmp_path)
    write_manifest(tmp_path)
    with open(tmp_path / "a.csv", "ab") as f:
        f.write(b"0")
    assert verify_manifest(tmp_path) == ["a.csv"]


def test_detects_missing_file(tmp_path):
    _make(tmp_path)
    write_manifest(tmp_path)
    (tmp_path / "sub" / "b.csv").unlink()
    assert verify_manifest(tmp_path) == ["sub/b.csv"]


def test_manifest_hash_stable(tmp_path):
    _make(tmp_path)
    write_manifest(tmp_path)
    first = manifest_hash(tmp_path)
    write_manifest(tmp_path)
    assert manifest_hash(tmp_path) == first
    assert len(first) == 64


def test_download_from_file_url_unzips_and_writes_manifest(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    archive = src / "data.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("MachineLearningCVE/one.csv", "x\n1\n")
    dest = tmp_path / "raw"
    download = _load_download()
    download.fetch(archive.as_uri(), dest)
    assert (dest / "MachineLearningCVE" / "one.csv").exists()
    assert verify_manifest(dest) == []
    assert "MachineLearningCVE/one.csv" in (dest / "manifest.json").read_text(encoding="utf-8")
