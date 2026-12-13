from __future__ import annotations

import gzip
from pathlib import Path
import sys


EXPERIMENT = Path(__file__).resolve().parents[1]
if str(EXPERIMENT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT))

from prepare_large_real_scalability import prepare_one


def test_prepare_one_accepts_explicit_nested_sizes(tmp_path):
    raw_root = tmp_path / "raw"
    raw_root.mkdir()
    raw = raw_root / "toy.txt.gz"
    with gzip.open(raw, "wt", encoding="utf-8") as stream:
        for repeat in range(4):
            for node in range(30):
                stream.write(f"{node} {(node + 1) % 30} {repeat * 30 + node}\n")

    datasets, audit = prepare_one(
        {
            "name": "Toy",
            "file": raw.name,
            "url": "https://example.invalid/toy",
            "official_nodes": 30,
            "official_events": 120,
        },
        raw_root,
        tmp_path / "out",
        sizes=[10, 20],
    )

    assert [dataset["nodes"] for dataset in datasets] == [10, 20]
    assert all((tmp_path / "out" / dataset["prepared"]).is_file() for dataset in datasets)
    assert [level["target_nodes"] for level in audit["levels"]] == [10, 20]

