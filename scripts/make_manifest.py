#!/usr/bin/env python3
"""Generate a SHA-256 manifest of all files under data/raw/ and data/processed/."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(data_root: Path = Path("data")) -> dict:
    entries = []
    for sub in ("raw", "processed"):
        base = data_root / sub
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and not p.name.startswith("."):
                entries.append(
                    {
                        "path": str(p.relative_to(data_root)),
                        "size_bytes": p.stat().st_size,
                        "sha256": sha256_file(p),
                    }
                )
    return {
        "generated_utc": datetime.now(UTC).isoformat(),
        "file_count": len(entries),
        "total_bytes": sum(e["size_bytes"] for e in entries),
        "files": entries,
    }


def main() -> None:
    data_root = Path("data")
    (data_root / "raw").mkdir(parents=True, exist_ok=True)
    (data_root / "processed").mkdir(parents=True, exist_ok=True)
    manifest = build_manifest(data_root)
    out_path = data_root / "manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}: {manifest['file_count']} files, {manifest['total_bytes']} bytes")


if __name__ == "__main__":
    main()
