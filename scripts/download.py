"""Fetch (optionally) and fingerprint the raw CICIDS2017 CSVs.

With --url: download into data/raw/<dataset>/, unzip if it is a zip, write the manifest.
Without --url: write the manifest for hand-placed files, or verify it if one exists.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

from idsbase.config import DATASETS, Paths
from idsbase.data.manifest import MANIFEST_NAME, verify_manifest, write_manifest


class DownloadError(Exception):
    """The downloaded content is unusable (bad archive, wrong file type, no CSVs)."""


def _safe_extract(archive: zipfile.ZipFile, dest: Path) -> None:
    """Extract archive into dest, rejecting path traversal and symlinks (validates all first)."""
    root = dest.resolve()
    for info in archive.infolist():
        if (info.external_attr >> 16) & 0o170000 == 0o120000:
            raise DownloadError(f"zip member is a symlink: {info.filename!r}")
        if not (root / info.filename).resolve().is_relative_to(root):
            raise DownloadError(f"zip member escapes destination: {info.filename!r}")
    archive.extractall(dest)


def fetch(url: str, dest: Path) -> dict[str, str]:
    """Download url into dest, unzip if needed, and write the manifest."""
    dest.mkdir(parents=True, exist_ok=True)
    name = Path(url.split("?")[0]).name or "download"
    target = dest / name
    part = dest / (name + ".part")
    try:
        with urllib.request.urlopen(url) as resp, open(part, "wb") as out:
            shutil.copyfileobj(resp, out)
        if zipfile.is_zipfile(part):
            with zipfile.ZipFile(part) as z:
                _safe_extract(z, dest)
        elif name.lower().endswith(".csv"):
            part.replace(target)
        else:
            raise DownloadError(f"downloaded file {name!r} is not a zip or CSV")
    finally:
        part.unlink(missing_ok=True)
    manifest = write_manifest(dest)
    if not manifest:
        raise DownloadError("download contained no CSV files")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--url", help="download this URL into data/raw/<dataset>/")
    args = parser.parse_args(argv)

    dest = Paths.default().raw(args.dataset)
    if args.url:
        try:
            manifest = fetch(args.url, dest)
        except (OSError, DownloadError, zipfile.BadZipFile) as exc:  # URLError is an OSError
            print(f"download failed: {exc}", file=sys.stderr)
            return 1
        print(f"downloaded; manifest has {len(manifest)} CSV files")
        return 0
    if not dest.is_dir():
        print(f"{dest} does not exist; place the CSVs there or pass --url", file=sys.stderr)
        return 1
    if (dest / MANIFEST_NAME).exists():
        bad = verify_manifest(dest)
        if bad:
            print("MISMATCH:", *bad, sep="\n  ", file=sys.stderr)
            return 1
        print("manifest verified")
        return 0
    manifest = write_manifest(dest)
    print(f"manifest written for {len(manifest)} CSV files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
