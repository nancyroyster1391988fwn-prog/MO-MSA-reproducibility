"""GPU scaling study on nested WikiTalk and StackOverflow-A2Q samples."""

from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path
import shutil
import sys


HERE = Path(__file__).resolve()
EXPERIMENT = HERE.parent if HERE.parent.name == "experiment" else HERE.parents[2]
if str(EXPERIMENT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT))

import run_posthoc_communication_gpu as base
import run_scalability_gpu as measured
from prepare_large_real_scalability import prepare_all


DEFAULT = EXPERIMENT / "results" / "large_real_scalability_gpu"
METHODS = ["MO-MSA-v3", "MOEA/D", "Random"]


def prepare(out: Path) -> None:
    if (out / "protocol.json").exists():
        raise RuntimeError("Protocol already exists; choose a fresh --out or use --start")
    raw = EXPERIMENT.parent / "data" / "large_temporal"
    datasets = prepare_all(raw, out)

    source = EXPERIMENT / "imexp"
    if not source.is_dir():
        raise RuntimeError("Experiment source package is missing")
    shutil.copytree(source, out / "frozen" / "imexp",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(HERE, out / "runner_snapshot.py")

    protocol = {
        "created_at": base.stamp(),
        "design": "nested real temporal-network GPU scalability benchmark",
        "device": "cuda:0",
        "runs": 5,
        "methods": METHODS,
        "datasets": datasets,
        "population": 21,
        "budget": 20,
        "unique_limit": 84,
        "search_cascades": 8,
        "final_cascades": 64,
        "archive_size": 60,
        "validation_front_size": 12,
        "seed_start": 9_411_000,
        "workers": 1,
        "torch_threads": 2,
        "metrics": "fixed natural normalization and pooled empirical IGD+ reference separately within each network-size level",
        "statistics": "five paired seeds; descriptive size-time, size-memory, HV and IGD+ curves",
        "runtime": "exclusive single visible A800; synchronized wall time and peak CUDA allocated memory per job",
        "preprocessing": "nested top-activity node sets of 10K, 100K and 1M; deterministic sampling to approximately 4n chronologically ordered real events",
        "groups": "eight balanced activity strata used only to retain the three-objective evaluator at scale",
        "scope": "scalability evidence, not protected-attribute or structural-community fairness evidence; light 84-evaluation protocol",
        "preparation_report_sha256": base.digest(out / "preparation_report.json"),
        "source_sha256": {path.name: base.digest(path) for path in (out / "frozen" / "imexp").glob("*.py")},
        "runner_sha256": base.digest(out / "runner_snapshot.py"),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ["numpy", "pandas", "scipy", "torch", "pymoo", "networkx"]
        },
    }
    base.atomic_json(out / "protocol.json", protocol)
    base.atomic_json(out / "status.json", {
        "state": "prepared",
        "completed": 0,
        "total": protocol["runs"] * len(METHODS) * len(datasets),
        "updated_at": base.stamp(),
    })
    print(json.dumps({
        "datasets": len(datasets),
        "jobs": protocol["runs"] * len(METHODS) * len(datasets),
        "output": str(out),
    }, indent=2))


base.DEFAULT = DEFAULT
base.prepare = prepare
base.work = measured.work_with_resources
base.aggregate_dataset = measured.aggregate_with_resources


if __name__ == "__main__":
    base.main()
