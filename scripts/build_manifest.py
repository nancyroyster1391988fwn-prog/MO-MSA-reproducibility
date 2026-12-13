"""Regenerate SHA-256 manifests for files distributed under data/."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EXCLUDED_PARTS = {"raw", "large_temporal", "stackoverflow"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    files = []
    for path in sorted(DATA.rglob("*")):
        if not path.is_file() or path.name.startswith("MANIFEST"):
            continue
        relative = path.relative_to(DATA)
        if any(part in EXCLUDED_PARTS for part in relative.parts):
            continue
        files.append({
            "path": relative.as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        })
    (DATA / "MANIFEST.json").write_text(
        json.dumps({"files": files}, indent=2) + "\n", encoding="utf-8"
    )
    (DATA / "MANIFEST.sha256").write_text(
        "".join(f"{item['sha256']}  {item['path']}\n" for item in files),
        encoding="utf-8",
    )
    print(f"wrote manifests for {len(files)} files")


if __name__ == "__main__":
    main()

