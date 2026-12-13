"""WikiTalk-only 10K/100K/1M GPU scalability experiment."""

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
from prepare_large_real_scalability import (EVENTS_PER_NODE, GROUPS, SIZES,
                                             SPECS, prepare_one)


DEFAULT = EXPERIMENT / "results" / "wikitalk_scalability_gpu"
METHODS = ["MO-MSA-v3", "MOEA/D", "Random"]


def prepare(out: Path) -> None:
    if (out / "protocol.json").exists():
        raise RuntimeError("Protocol already exists; choose a fresh --out or use --start")
    out.mkdir(parents=True, exist_ok=True)
    raw_root = EXPERIMENT.parent / "data" / "large_temporal"
    datasets, audit = prepare_one(SPECS[0], raw_root, out)
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "design": "nested activity-ranked WikiTalk temporal scalability samples",
        "node_levels": SIZES,
        "maximum_events_per_level": f"approximately {EVENTS_PER_NODE}n with mandatory node-coverage edges",
        "groups": f"{GROUPS} balanced activity strata; evaluation proxy only",
        "probability": 0.03,
        "scope": "runtime/memory/quality stability under scale; not protected-attribute fairness evidence",
        "family": audit,
    }
    base.atomic_json(out / "preparation_report.json", report)
    base.atomic_json(out / "datasets.json", datasets)

    source = EXPERIMENT / "imexp"
    if not source.is_dir():
        raise RuntimeError("Experiment source package is missing")
    shutil.copytree(source, out / "frozen" / "imexp",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(HERE, out / "runner_snapshot.py")

    protocol = {
        "created_at": base.stamp(),
        "design": "WikiTalk nested real temporal-network GPU scalability benchmark",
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
        "metrics": "fixed natural normalization; empirical IGD+ reference separately within each size",
        "statistics": "five paired seeds; descriptive size-time, size-memory, HV and IGD+ curves",
        "runtime": "exclusive single visible A800; synchronized wall time and peak CUDA allocated memory per job",
        "preprocessing": "nested top-activity WikiTalk node sets at 10K, 100K and 1M; mandatory node-coverage edges plus deterministic sampling to approximately 4n chronologically ordered events",
        "groups": "eight balanced activity strata used only to retain the three-objective evaluator at scale",
        "scope": "scalability evidence only; light 84-unique-evaluation protocol, not a replacement for the 30-run quality comparison",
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
        "state": "prepared", "completed": 0,
        "total": protocol["runs"] * len(METHODS) * len(datasets),
        "updated_at": base.stamp(),
    })
    print(json.dumps({
        "datasets": [{key: dataset[key] for key in [
            "name", "nodes", "events", "active_nodes_after_event_sampling",
            "isolated_selected_nodes"
        ]} for dataset in datasets],
        "jobs": protocol["runs"] * len(METHODS) * len(datasets),
        "output": str(out),
    }, indent=2))


base.DEFAULT = DEFAULT
base.prepare = prepare
base.work = measured.work_with_resources
base.aggregate_dataset = measured.aggregate_with_resources


if __name__ == "__main__":
    base.main()
