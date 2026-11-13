import importlib.util
import zipfile
from pathlib import Path

import pytest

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


def test_zip_slip_member_rejected(tmp_path):
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("ok.csv", "x\n1\n")
        z.writestr("../evil.csv", "x\n2\n")
    dest = tmp_path / "raw"
    download = _load_download()
    with pytest.raises(download.DownloadError):
        download.fetch(archive.as_uri(), dest)
    assert not (tmp_path / "evil.csv").exists()
    assert not (dest / "ok.csv").exists()


def test_symlink_member_rejected(tmp_path):
    archive = tmp_path / "link.zip"
    with zipfile.ZipFile(archive, "w") as z:
        info = zipfile.ZipInfo("link.csv")
        info.external_attr = (0o120777 << 16)
        z.writestr(info, "/etc/passwd")
    download = _load_download()
    with pytest.raises(download.DownloadError):
        download.fetch(archive.as_uri(), tmp_path / "raw")
    assert not (tmp_path / "raw" / "link.csv").exists()


def test_non_zip_non_csv_rejected_and_removed(tmp_path):
    page = tmp_path / "signup.html"
    page.write_text("<html>sign up</html>", encoding="utf-8")
    dest = tmp_path / "raw"
    download = _load_download()
    with pytest.raises(download.DownloadError, match="not a zip or CSV"):
        download.fetch(page.as_uri(), dest)
    assert list(dest.iterdir()) == []


def test_zip_without_csv_rejected(tmp_path):
    archive = tmp_path / "empty.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("readme.txt", "hi")
    download = _load_download()
    with pytest.raises(download.DownloadError, match="no CSV"):
        download.fetch(archive.as_uri(), tmp_path / "raw")


def test_plain_csv_download_kept(tmp_path):
    src = tmp_path / "plain.csv"
    src.write_text("x\n1\n", encoding="utf-8")
    dest = tmp_path / "raw"
    _load_download().fetch(src.as_uri(), dest)
    assert verify_manifest(dest) == []
    assert not list(dest.glob("*.part"))


def test_main_returns_1_on_missing_url(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("IDS_ROOT", str(tmp_path / "root"))
    missing = (tmp_path / "nope.zip").as_uri()
    code = _load_download().main(["--dataset", "original", "--url", missing])
    assert code == 1
    assert capsys.readouterr().err.strip()
