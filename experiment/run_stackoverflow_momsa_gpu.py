"""MO-MSA scalability study on 100K/1M/2M StackOverflow-A2Q samples.

The experiment is intentionally a focused feasibility run for MO-MSA-v3.  It
measures synchronized wall time, peak CUDA memory, and the validated Pareto
archive on nested activity-ranked samples from the real SNAP temporal stream.
It is not a substitute for the equal-budget multi-algorithm comparison.
"""

from __future__ import annotations

from datetime import datetime, timezone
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
from prepare_large_real_scalability import EVENTS_PER_NODE, GROUPS, SPECS, prepare_one


DEFAULT = EXPERIMENT / "results" / "stackoverflow_momsa_scalability_gpu"
METHODS = ["MO-MSA-v3"]
LEVELS = [100_000, 1_000_000, 2_000_000]


def prepare(out: Path) -> None:
    if (out / "protocol.json").exists():
        raise RuntimeError("Protocol already exists; choose a fresh --out or use --start")
    out.mkdir(parents=True, exist_ok=True)
    raw_root = EXPERIMENT.parent / "data" / "large_temporal"
    datasets, audit = prepare_one(SPECS[1], raw_root, out, sizes=LEVELS)
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "design": "nested activity-ranked StackOverflow-A2Q temporal scalability samples",
        "node_levels": LEVELS,
        "maximum_events_per_level": (
            f"approximately {EVENTS_PER_NODE}n with mandatory node-coverage edges"
        ),
        "groups": f"{GROUPS} balanced activity strata; evaluation proxy only",
        "probability": 0.03,
        "scope": (
            "MO-MSA feasibility, runtime, memory, and archive stability at up to "
            "two million real-network nodes; not protected-attribute fairness evidence"
        ),
        "family": audit,
    }
    base.atomic_json(out / "preparation_report.json", report)
    base.atomic_json(out / "datasets.json", datasets)

    source = EXPERIMENT / "imexp"
    if not source.is_dir():
        raise RuntimeError("Experiment source package is missing")
    shutil.copytree(
        source,
        out / "frozen" / "imexp",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    shutil.copy2(HERE, out / "runner_snapshot.py")

    protocol = {
        "created_at": base.stamp(),
        "design": "MO-MSA real temporal-network GPU feasibility benchmark",
        "device": "cuda:0",
        "runs": 3,
        "methods": METHODS,
        "datasets": datasets,
        "population": 15,
        "budget": 20,
        "unique_limit": 60,
        "search_cascades": 4,
        "final_cascades": 32,
        "archive_size": 40,
        "validation_front_size": 8,
        "seed_start": 12_613_000,
        "workers": 1,
        "torch_threads": 2,
        "metrics": "fixed natural normalization; pooled empirical IGD+ reference within each size",
        "statistics": "three paired seeds; descriptive scaling evidence only",
        "runtime": (
            "exclusive single visible A800; synchronized wall time and peak CUDA "
            "allocated memory per run"
        ),
        "preprocessing": (
            "nested top-activity StackOverflow-A2Q node sets at 100K, 1M, and 2M; "
            "mandatory node-coverage edges plus deterministic sampling to approximately "
            "4n chronologically ordered events"
        ),
        "groups": (
            "eight balanced activity strata used only to retain the three-objective "
            "evaluator at scale"
        ),
        "scope": (
            "focused MO-MSA-v3 scalability test with 60 unique evaluations; not an "
            "equal-budget comparison against external algorithms"
        ),
        "preparation_report_sha256": base.digest(out / "preparation_report.json"),
        "source_sha256": {
            path.name: base.digest(path)
            for path in (out / "frozen" / "imexp").glob("*.py")
        },
        "runner_sha256": base.digest(out / "runner_snapshot.py"),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ["numpy", "pandas", "scipy", "torch", "pymoo", "networkx"]
        },
    }
    base.atomic_json(out / "protocol.json", protocol)
    base.atomic_json(
        out / "status.json",
        {
            "state": "prepared",
            "completed": 0,
            "total": protocol["runs"] * len(METHODS) * len(datasets),
            "updated_at": base.stamp(),
        },
    )
    print(
        json.dumps(
            {
                "datasets": [
                    {
                        key: dataset[key]
                        for key in [
                            "name",
                            "nodes",
                            "events",
                            "active_nodes_after_event_sampling",
                            "isolated_selected_nodes",
                        ]
                    }
                    for dataset in datasets
                ],
                "jobs": protocol["runs"] * len(METHODS) * len(datasets),
                "output": str(out),
            },
            indent=2,
        )
    )


base.DEFAULT = DEFAULT
base.prepare = prepare
base.work = measured.work_with_resources
base.aggregate_dataset = measured.aggregate_with_resources


if __name__ == "__main__":
    base.main()
