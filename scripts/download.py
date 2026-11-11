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


def fetch(url: str, dest: Path) -> dict[str, str]:
    """Download url into dest, unzip if needed, and write the manifest."""
    dest.mkdir(parents=True, exist_ok=True)
    name = Path(url.split("?")[0]).name or "download"
    target = dest / name
    with urllib.request.urlopen(url) as resp, open(target, "wb") as out:
        shutil.copyfileobj(resp, out)
    if zipfile.is_zipfile(target):
        with zipfile.ZipFile(target) as z:
            z.extractall(dest)
        target.unlink()
    return write_manifest(dest)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--url", help="download this URL into data/raw/<dataset>/")
    args = parser.parse_args(argv)

    dest = Paths.default().raw(args.dataset)
    if args.url:
        manifest = fetch(args.url, dest)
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
