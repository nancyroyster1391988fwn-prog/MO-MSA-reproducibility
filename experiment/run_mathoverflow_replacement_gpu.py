"""Thirty-run GPU benchmark on the SNAP MathOverflow temporal network.

Unlike the three held-out communication extensions, this replacement is an
offline fully observed temporal network. Structural communities are therefore
defined on the complete aggregated topology and all directed events are used
for diffusion. This distinction must be reported explicitly in the paper.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys

import networkx as nx
import numpy as np


HERE = Path(__file__).resolve()
EXPERIMENT = HERE.parent if HERE.parent.name == "experiment" else HERE.parents[2]
if str(EXPERIMENT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT))

import run_posthoc_communication_gpu as base
from prepare_posthoc_communication import deterministic_node_key, iter_events


DEFAULT = EXPERIMENT / "results" / "mathoverflow_replacement_gpu_30"
METHODS = list(base.METHODS)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_full_mathoverflow(raw: Path, out: Path) -> tuple[dict, dict]:
    """Prepare all MathOverflow events and full-topology structural groups."""
    events = list(iter_events(raw, "stackexchange"))
    nodes = sorted(
        {source for _, source, _, _ in events} |
        {target for _, _, target, _ in events},
        key=deterministic_node_key,
    )
    index = {node: position for position, node in enumerate(nodes)}
    events.sort(key=lambda item: (
        item[0], deterministic_node_key(item[1]), deterministic_node_key(item[2])
    ))
    source = np.asarray([index[item[1]] for item in events], dtype=np.int64)
    target = np.asarray([index[item[2]] for item in events], dtype=np.int64)
    time = np.asarray([item[0] for item in events], dtype=np.float64)

    graph = nx.Graph()
    graph.add_nodes_from(range(len(nodes)))
    for u, v in zip(source, target):
        u, v = int(u), int(v)
        if graph.has_edge(u, v):
            graph[u][v]["weight"] += 1
        else:
            graph.add_edge(u, v, weight=1)
    communities = list(nx.community.louvain_communities(
        graph, weight="weight", resolution=1.0, seed=20261211
    ))
    communities.sort(key=lambda members: (-len(members), min(members)))
    group_of = np.empty(len(nodes), dtype=np.int64)
    for community_index, members in enumerate(communities):
        label = community_index if community_index < 6 else 6
        group_of[np.fromiter(members, dtype=np.int64)] = label
    labels = [f"C{i + 1}" for i in range(min(6, len(communities)))]
    if len(communities) > 6:
        labels.append("Other")
    group_sizes = np.bincount(group_of, minlength=len(labels)).tolist()

    degree = np.bincount(source, minlength=len(nodes)) + np.bincount(target, minlength=len(nodes))
    ranked = np.lexsort((np.arange(len(nodes)), degree))
    positions = np.linspace(0, len(nodes) - 1, 16, dtype=int)
    calibration_nodes = [nodes[int(ranked[position])] for position in positions]

    relative = "inputs/mathoverflow.npz"
    prepared = out / relative
    prepared.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        prepared,
        node_ids=np.asarray(nodes), source=source, target=target, time=time,
        probability=np.zeros(len(events), dtype=np.float64),
        rating=np.zeros(len(events), dtype=np.float64), groups=group_of,
    )
    dataset = {
        "name": "mathoverflow",
        "kind": "communication_directed",
        "prepared": relative,
        "nodes": len(nodes),
        "events": len(events),
        "group_labels": labels,
        "group_sizes": group_sizes,
        "calibration_seed_nodes": calibration_nodes,
        "raw_file": raw.name,
        "raw_bytes": raw.stat().st_size,
        "raw_sha256": sha256(raw),
        "source_url": "https://snap.stanford.edu/data/sx-mathoverflow.html",
    }
    audit = {
        "dataset": "mathoverflow",
        "retained_nodes": len(nodes),
        "retained_events": len(events),
        "time_min": int(time.min()),
        "time_max": int(time.max()),
        "louvain_communities_before_merge": len(communities),
        "group_sizes": dict(zip(labels, group_sizes)),
        "community_construction": "Louvain on the complete undirected weighted event aggregation",
        "temporal_direction": "all non-self directed events retained and chronologically ordered",
        "calibration_seed_nodes": calibration_nodes,
    }
    return dataset, audit


def prepare(out: Path) -> None:
    if (out / "protocol.json").exists():
        raise RuntimeError("Protocol already exists; choose a fresh --out or use --start to resume")
    out.mkdir(parents=True, exist_ok=True)
    raw = EXPERIMENT.parent / "data" / "stackoverflow" / "sx-mathoverflow.txt.gz"
    if not raw.is_file():
        raise FileNotFoundError(raw)
    dataset, audit = prepare_full_mathoverflow(raw, out)
    if dataset["nodes"] < 10_000:
        raise RuntimeError(f"Prepared MathOverflow has only {dataset['nodes']} retained nodes")
    base.atomic_json(
        out / "preparation_report.json",
        {
            "created_at": base.stamp(),
            "design": "revision-stage MathOverflow replacement benchmark",
            "policy": {
                "node_selection": "all nodes in the complete official MathOverflow event archive",
                "evaluation": "all non-self directed events in chronological order",
                "groups": "six largest Louvain full-topology communities separate; remaining communities merged as Other",
                "interpretation": "structural-community fairness, not protected-attribute fairness",
                "scope_warning": "offline fully observed replacement; unlike held-out extensions, no prefix/evaluation split",
            },
            "dataset": audit,
        },
    )

    frozen = out / "frozen"
    source = EXPERIMENT / "imexp"
    if not source.is_dir():
        raise RuntimeError("Experiment source package is missing")
    shutil.copytree(source, frozen / "imexp", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    # Algorithm-independent probability calibration is identical to the
    # communication extension protocol.
    base.calibrate_probabilities(out, [dataset], "cuda:0")
    shutil.copy2(HERE, out / "runner_snapshot.py")

    protocol = {
        "created_at": base.stamp(),
        "design": "revision-stage real-network replacement benchmark on SNAP MathOverflow",
        "device": "cuda:0",
        "runs": 30,
        "methods": METHODS,
        "datasets": [dataset],
        "population": 21,
        "budget": 20,
        "unique_limit": 336,
        "search_cascades": 64,
        "final_cascades": 1024,
        "archive_size": 100,
        "validation_front_size": 20,
        "seed_start": 5_214_400,
        "workers": 1,
        "torch_threads": 2,
        "metrics": "natural fixed bounds spread/n, seed_size/budget, fairness/1; HV min reference=(1.1,1.1,1.1); empirical IGD+ reference pooled within the complete dataset",
        "statistics": "paired Wilcoxon; Holm over all 45 method pairs per metric; 30 paired algorithm/MC seeds",
        "degree": "unweighted event out-degree ranking; deterministic node-id tie break; prefixes k=1..20; cheap reference only",
        "runtime": "one CUDA worker on a single visible GPU; two CPU threads; no concurrent jobs",
        "preprocessing": "all official directed MathOverflow events retained; Louvain groups built on the complete undirected weighted aggregation; no node truncation",
        "calibration": "algorithm-independent p in {.001,.003,.01,.03,.05,.1}, closest median one-seed spread to 10%",
        "scope": "offline structural-community benchmark on the complete MathOverflow temporal network; revision-stage and not preregistered evidence",
        "preparation_report_sha256": sha256(out / "preparation_report.json"),
        "calibration_report_sha256": sha256(out / "calibration_report.json"),
        "source_sha256": {path.name: sha256(path) for path in (frozen / "imexp").glob("*.py")},
        "runner_sha256": sha256(out / "runner_snapshot.py"),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ["numpy", "pandas", "scipy", "torch", "pymoo", "networkx"]
        },
    }
    base.atomic_json(out / "protocol.json", protocol)
    base.atomic_json(
        out / "status.json",
        {"state": "prepared", "completed": 0, "total": 30 * len(METHODS), "updated_at": base.stamp()},
    )
    print(json.dumps(dataset, indent=2))


# Patch the reusable checkpoint manager before dispatching its CLI.  The copied
# runner snapshot executes the same assignments when started on the server.
base.DEFAULT = DEFAULT
base.prepare = prepare


if __name__ == "__main__":
    base.main()
