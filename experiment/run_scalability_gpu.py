"""Controlled GPU scalability benchmark at 10^4, 10^5, and 10^6 nodes.

This is deliberately a light, equal-budget scalability protocol rather than a
replacement for the full 30-run quality benchmark. It measures wall time,
peak CUDA memory, and Pareto quality under one sparse temporal generator.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys

import numpy as np


HERE = Path(__file__).resolve()
EXPERIMENT = HERE.parent if HERE.parent.name == "experiment" else HERE.parents[2]
if str(EXPERIMENT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT))

import run_posthoc_communication_gpu as base


DEFAULT = EXPERIMENT / "results" / "scalability_gpu"
METHODS = ["MO-MSA-v3", "MOEA/D", "Random"]
SIZES = [10_000, 100_000, 1_000_000]
EVENTS_PER_NODE = 4
GROUP_COUNT = 8
TIME_STEPS = 64
GENERATOR_SEED = 20261211


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def make_network(path: Path, nodes: int, seed: int) -> dict:
    """Generate one deterministic sparse temporal network in O(n+m) memory."""
    rng = np.random.default_rng(seed)
    events = EVENTS_PER_NODE * nodes
    source = rng.integers(0, nodes, size=events, dtype=np.int64)
    source_group = source % GROUP_COUNT
    within = rng.random(events) < 0.80

    local_index = rng.integers(0, (nodes + GROUP_COUNT - 1) // GROUP_COUNT,
                               size=events, dtype=np.int64)
    target_within = (local_index * GROUP_COUNT + source_group) % nodes
    shift = rng.integers(1, GROUP_COUNT, size=events, dtype=np.int64)
    target_cross_group = (source_group + shift) % GROUP_COUNT
    target_cross = (local_index * GROUP_COUNT + target_cross_group) % nodes
    target = np.where(within, target_within, target_cross).astype(np.int64)
    self_loop = target == source
    target[self_loop] = (target[self_loop] + GROUP_COUNT) % nodes

    # Random event order within each of 64 ordered time slices.
    order = rng.permutation(events)
    source = source[order]
    target = target[order]
    time = np.repeat(np.arange(TIME_STEPS, dtype=np.float64),
                     (events + TIME_STEPS - 1) // TIME_STEPS)[:events]
    probability = np.full(events, 0.03, dtype=np.float32)
    groups = np.arange(nodes, dtype=np.int64) % GROUP_COUNT
    node_ids = np.arange(nodes, dtype=np.int64)
    rating = np.zeros(events, dtype=np.float32)

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, node_ids=node_ids, source=source, target=target,
                        time=time, probability=probability, rating=rating,
                        groups=groups)
    return {
        "name": f"Scale-{nodes}",
        "kind": "synthetic_scalability_directed",
        "prepared": path.relative_to(path.parents[1]).as_posix(),
        "nodes": nodes,
        "events": events,
        "group_labels": [f"G{i + 1}" for i in range(GROUP_COUNT)],
        "group_sizes": np.bincount(groups, minlength=GROUP_COUNT).tolist(),
        "calibrated_probability": 0.03,
        "prepared_sha256": sha256(path),
        "generator_seed": seed,
    }


def prepare(out: Path) -> None:
    if (out / "protocol.json").exists():
        raise RuntimeError("Protocol already exists; choose a fresh --out or use --start")
    out.mkdir(parents=True, exist_ok=True)
    datasets = [
        make_network(out / "inputs" / f"scale_{nodes}.npz", nodes,
                     GENERATOR_SEED + index * 1000)
        for index, nodes in enumerate(SIZES)
    ]

    frozen = out / "frozen"
    source = EXPERIMENT / "imexp"
    if not source.is_dir():
        raise RuntimeError("Experiment source package is missing")
    shutil.copytree(source, frozen / "imexp",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(HERE, out / "runner_snapshot.py")

    generator = {
        "family": "controlled sparse temporal stochastic block network",
        "sizes": SIZES,
        "events_per_node": EVENTS_PER_NODE,
        "groups": GROUP_COUNT,
        "time_steps": TIME_STEPS,
        "within_group_event_probability": 0.80,
        "propagation_probability": 0.03,
        "seed": GENERATOR_SEED,
        "purpose": "controlled scaling only; not evidence of real-network effectiveness",
    }
    base.atomic_json(out / "generator.json", generator)
    protocol = {
        "created_at": base.stamp(),
        "design": "equal-budget controlled sparse temporal-network GPU scalability benchmark",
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
        "seed_start": 7_611_000,
        "workers": 1,
        "torch_threads": 2,
        "metrics": "natural fixed bounds and pooled empirical IGD+ reference within each size",
        "statistics": "five paired seeds; descriptive scaling curves, not a substitute for 30-run significance analysis",
        "runtime": "one CUDA worker on one visible A800; synchronized wall time; peak CUDA allocated memory per job",
        "scope": "light scaling protocol at 10^4, 10^5, 10^6 nodes with m=4n; three methods at the same 84-unique-evaluation budget",
        "generator_sha256": sha256(out / "generator.json"),
        "source_sha256": {path.name: sha256(path) for path in (frozen / "imexp").glob("*.py")},
        "runner_sha256": sha256(out / "runner_snapshot.py"),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ["numpy", "pandas", "scipy", "torch", "pymoo", "networkx"]
        },
    }
    base.atomic_json(out / "protocol.json", protocol)
    base.atomic_json(out / "status.json", {
        "state": "prepared", "completed": 0,
        "total": len(SIZES) * protocol["runs"] * len(METHODS),
        "updated_at": base.stamp(),
    })
    print(json.dumps(datasets, indent=2))


ORIGINAL_WORK = base.work
ORIGINAL_AGGREGATE_DATASET = base.aggregate_dataset


def work_with_resources(out_string, job):
    """Run one frozen job and append synchronized CUDA resource measures."""
    import torch

    if torch.cuda.is_available():
        # CUDA_VISIBLE_DEVICES remaps the selected physical GPU to logical
        # cuda:0.  Use the current device API instead of passing an integer;
        # some recent PyTorch/CUDA combinations reject the latter with
        # ``RuntimeError: Invalid device argument``.
        torch.cuda.set_device("cuda:0")
        torch.empty(1, device="cuda:0")  # initialize the CUDA context
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    result = ORIGINAL_WORK(out_string, job)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        peak = int(torch.cuda.max_memory_allocated())
    else:
        peak = 0

    out = Path(out_string)
    protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
    result_file = base.result_path(out, job, protocol)
    record = json.loads(result_file.read_text(encoding="utf-8"))
    spec = protocol["datasets"][job[0]]
    record["nodes"] = int(spec["nodes"])
    record["events"] = int(spec["events"])
    record["peak_cuda_bytes"] = peak
    record["evaluations_per_second"] = (
        record["unique_evaluations"] / record["search_seconds"]
        if record["search_seconds"] > 0 else None
    )
    record["event_cascade_evaluations_per_second"] = (
        record["unique_evaluations"] * spec["events"] * protocol["search_cascades"]
        / record["search_seconds"] if record["search_seconds"] > 0 else None
    )
    base.atomic_json(result_file, record)
    result["peak_cuda_bytes"] = peak
    return result


def aggregate_with_resources(out, dataset_index, protocol):
    import pandas as pd

    ORIGINAL_AGGREGATE_DATASET(out, dataset_index, protocol)
    folder = out / "summaries" / protocol["datasets"][dataset_index]["name"]
    metrics_path = folder / "run_metrics.csv"
    metrics = pd.read_csv(metrics_path)
    extras = []
    for run in range(protocol["runs"]):
        for method in protocol["methods"]:
            record = json.loads(base.result_path(
                out, (dataset_index, run, method), protocol
            ).read_text(encoding="utf-8"))
            extras.append({
                "run": run,
                "algorithm": method,
                "nodes": record["nodes"],
                "events": record["events"],
                "peak_cuda_bytes": record["peak_cuda_bytes"],
                "evaluations_per_second": record["evaluations_per_second"],
                "event_cascade_evaluations_per_second": record["event_cascade_evaluations_per_second"],
            })
    enriched = metrics.merge(pd.DataFrame(extras), on=["run", "algorithm"], how="left",
                             validate="one_to_one")
    enriched.to_csv(metrics_path, index=False)
    enriched.groupby("algorithm")[[
        "hv", "igd_plus", "search_seconds", "total_seconds",
        "peak_cuda_bytes", "evaluations_per_second",
        "event_cascade_evaluations_per_second",
    ]].agg(["mean", "std", "median"]).to_csv(folder / "summary.csv")


base.DEFAULT = DEFAULT
base.prepare = prepare
base.work = work_with_resources
base.aggregate_dataset = aggregate_with_resources


if __name__ == "__main__":
    base.main()
