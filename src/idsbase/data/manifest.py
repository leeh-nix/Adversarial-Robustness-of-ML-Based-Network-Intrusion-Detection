"""SHA-256 manifest of the raw CSV files, so runs can prove which data they used."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

MANIFEST_NAME = "manifest.json"
_CHUNK = 1024 * 1024


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(raw_dir: Path) -> dict[str, str]:
    """Hash every *.csv under raw_dir and write raw_dir/manifest.json."""
    raw_dir = Path(raw_dir)
    manifest = {
        p.relative_to(raw_dir).as_posix(): _sha256(p) for p in sorted(raw_dir.rglob("*.csv"))
    }
    (raw_dir / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest


def _read(raw_dir: Path) -> dict[str, str]:
    return json.loads((Path(raw_dir) / MANIFEST_NAME).read_text(encoding="utf-8"))


def verify_manifest(raw_dir: Path) -> list[str]:
    """Return relative paths that are missing or whose hash changed (empty means OK)."""
    raw_dir = Path(raw_dir)
    bad = []
    for rel, digest in sorted(_read(raw_dir).items()):
        p = raw_dir / rel
        if not p.is_file() or _sha256(p) != digest:
            bad.append(rel)
    return bad


def manifest_hash(raw_dir: Path) -> str:
    """SHA-256 of the sorted manifest JSON; recorded in run metadata."""
    canonical = json.dumps(_read(raw_dir), sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
