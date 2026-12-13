"""Prepare directed communication networks for post-hoc robustness experiments."""
from __future__ import annotations

import gzip
import hashlib
import json
from array import array
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import networkx as nx
import numpy as np


SPECS = [
    {
        "name": "askubuntu",
        "file": "sx-askubuntu.txt.gz",
        "format": "stackexchange",
        "url": "https://snap.stanford.edu/data/sx-askubuntu.txt.gz",
    },
    {
        "name": "superuser",
        "file": "sx-superuser.txt.gz",
        "format": "stackexchange",
        "url": "https://snap.stanford.edu/data/sx-superuser.txt.gz",
    },
    {
        "name": "reddit_hyperlinks_body",
        "file": "soc-redditHyperlinks-body.tsv",
        "format": "reddit",
        "url": "https://snap.stanford.edu/data/soc-redditHyperlinks-body.tsv",
    },
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _open(path: Path):
    return gzip.open(path, "rt", encoding="utf-8", errors="strict") if path.suffix == ".gz" else path.open("r", encoding="utf-8", errors="strict")


def iter_events(path: Path, kind: str):
    """Yield timestamp, source, target, optional sentiment from an official raw file."""
    with _open(path) as stream:
        for line_no, raw in enumerate(stream, 1):
            line = raw.rstrip("\r\n")
            if not line:
                continue
            if kind == "stackexchange":
                fields = line.split()
                if len(fields) != 3:
                    raise ValueError(f"{path}:{line_no}: expected source target timestamp")
                source, target, stamp = fields
                try:
                    timestamp = int(stamp)
                except ValueError as exc:
                    raise ValueError(f"{path}:{line_no}: invalid timestamp") from exc
                sentiment = None
            elif kind == "reddit":
                if line_no == 1 and line.startswith("SOURCE_SUBREDDIT\t"):
                    continue
                fields = line.split("\t", 5)
                if len(fields) < 5:
                    raise ValueError(f"{path}:{line_no}: expected at least five TSV columns")
                source, target, _, stamp, label = fields[:5]
                try:
                    timestamp = int(datetime.fromisoformat(stamp).replace(tzinfo=timezone.utc).timestamp())
                    sentiment = int(label)
                except ValueError as exc:
                    raise ValueError(f"{path}:{line_no}: invalid timestamp or sentiment") from exc
            else:
                raise ValueError(f"unknown format: {kind}")
            if source != target:
                yield timestamp, source, target, sentiment


def deterministic_node_key(node: str):
    return (0, int(node)) if node.isdigit() else (1, node)


def choose_cutoff(path: Path, kind: str, prefix_fraction: float):
    stamps = array("q")
    sentiment = Counter()
    for timestamp, _, _, label in iter_events(path, kind):
        stamps.append(timestamp)
        if label is not None:
            sentiment[label] += 1
    if not stamps:
        raise ValueError(f"{path}: no events")
    values = np.frombuffer(stamps, dtype=np.int64)
    cutoff = int(np.quantile(values, prefix_fraction, method="higher"))
    return cutoff, len(stamps), dict(sorted(sentiment.items()))


def prepare_dataset(
    spec: dict,
    raw_dir: Path,
    output_root: Path,
    prefix_fraction: float,
    max_nodes: int,
    separate_communities: int,
    louvain_seed: int,
    calibration_seeds: int,
):
    raw = raw_dir / spec["file"]
    if not raw.is_file():
        raise FileNotFoundError(raw)
    cutoff, raw_events, sentiment_counts = choose_cutoff(raw, spec["format"], prefix_fraction)

    activity = Counter()
    prefix_events = 0
    for timestamp, source, target, _ in iter_events(raw, spec["format"]):
        if timestamp <= cutoff:
            activity[source] += 1
            activity[target] += 1
            prefix_events += 1
    if len(activity) < 21:
        raise ValueError(f"{spec['name']}: too few prefix nodes")
    selected = sorted(activity, key=lambda node: (-activity[node], deterministic_node_key(node)))[:max_nodes]
    selected_set = set(selected)

    graph = nx.Graph()
    graph.add_nodes_from(selected)
    evaluation: list[tuple[int, str, str]] = []
    evaluation_sentiment = Counter()
    prefix_internal = 0
    for timestamp, source, target, sentiment in iter_events(raw, spec["format"]):
        if source not in selected_set or target not in selected_set:
            continue
        if timestamp <= cutoff:
            prefix_internal += 1
            if graph.has_edge(source, target):
                graph[source][target]["weight"] += 1
            else:
                graph.add_edge(source, target, weight=1)
        else:
            evaluation.append((timestamp, source, target))
            if sentiment is not None:
                evaluation_sentiment[sentiment] += 1
    if not evaluation:
        raise ValueError(f"{spec['name']}: no retained evaluation events")

    communities = list(nx.community.louvain_communities(graph, weight="weight", resolution=1.0, seed=louvain_seed))
    communities.sort(key=lambda members: (-len(members), deterministic_node_key(min(members, key=deterministic_node_key))))
    group_of = {}
    for index, members in enumerate(communities):
        label = f"C{index + 1}" if index < separate_communities else "Other"
        for node in members:
            group_of[node] = label

    evaluation_nodes = {source for _, source, _ in evaluation} | {target for _, _, target in evaluation}
    removed_no_evaluation = sorted(selected_set - evaluation_nodes, key=deterministic_node_key)
    nodes = sorted(evaluation_nodes, key=deterministic_node_key)
    index = {node: i for i, node in enumerate(nodes)}
    labels = sorted({group_of[node] for node in nodes}, key=lambda label: (label == "Other", label))
    label_index = {label: i for i, label in enumerate(labels)}
    groups = np.asarray([label_index[group_of[node]] for node in nodes], dtype=np.int64)
    group_sizes = np.bincount(groups, minlength=len(labels)).tolist()
    if len(nodes) <= 20 or len(labels) < 2 or min(group_sizes) < 2:
        raise ValueError(f"{spec['name']}: invalid retained node/group structure")

    evaluation.sort(key=lambda item: (item[0], deterministic_node_key(item[1]), deterministic_node_key(item[2])))
    time = np.asarray([item[0] for item in evaluation], dtype=np.float64)
    source = np.asarray([index[item[1]] for item in evaluation], dtype=np.int64)
    target = np.asarray([index[item[2]] for item in evaluation], dtype=np.int64)
    if np.any(np.diff(time) < 0) or np.any(source == target):
        raise AssertionError(f"{spec['name']}: event ordering invariant failed")

    ranked_final = sorted(nodes, key=lambda node: (activity[node], deterministic_node_key(node)))
    positions = np.linspace(0, len(ranked_final) - 1, min(calibration_seeds, len(ranked_final)), dtype=int)
    calibration_nodes = [ranked_final[position] for position in positions]

    relative = f"inputs/{spec['name']}.npz"
    output = output_root / relative
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        node_ids=np.asarray(nodes),
        source=source,
        target=target,
        time=time,
        probability=np.zeros(len(source), dtype=np.float64),
        rating=np.zeros(len(source), dtype=np.float64),
        groups=groups,
    )
    dataset = {
        "name": spec["name"],
        "kind": "communication_directed",
        "prepared": relative,
        "nodes": len(nodes),
        "events": len(evaluation),
        "group_labels": labels,
        "group_sizes": group_sizes,
        "calibration_seed_nodes": calibration_nodes,
        "raw_file": spec["file"],
        "raw_bytes": raw.stat().st_size,
        "raw_sha256": sha256(raw),
        "source_url": spec["url"],
    }
    audit = {
        "dataset": spec["name"],
        "raw_events": raw_events,
        "raw_sentiment_counts": sentiment_counts,
        "prefix_cutoff_unix": cutoff,
        "prefix_events_all_nodes": prefix_events,
        "prefix_internal_events": prefix_internal,
        "prefix_nodes": len(activity),
        "selected_by_prefix_activity": len(selected),
        "selected_nodes_without_evaluation_events": len(removed_no_evaluation),
        "retained_nodes": len(nodes),
        "retained_evaluation_events": len(evaluation),
        "retained_evaluation_sentiment_counts": dict(sorted(evaluation_sentiment.items())),
        "louvain_communities_before_merge": len(communities),
        "group_sizes": dict(zip(labels, group_sizes)),
        "calibration_seed_nodes": calibration_nodes,
    }
    return dataset, audit


def prepare_all(
    raw_dir: Path,
    output_root: Path,
    prefix_fraction: float = 0.2,
    max_nodes: int = 10000,
    separate_communities: int = 6,
    louvain_seed: int = 20261207,
    calibration_seeds: int = 16,
):
    if not 0 < prefix_fraction < 1:
        raise ValueError("prefix_fraction must be in (0,1)")
    datasets, audits = [], []
    for spec in SPECS:
        dataset, audit = prepare_dataset(
            spec, raw_dir, output_root, prefix_fraction, max_nodes,
            separate_communities, louvain_seed, calibration_seeds,
        )
        datasets.append(dataset)
        audits.append(audit)
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "design": "post-hoc directed communication-network robustness analysis",
        "policy": {
            "prefix_fraction": prefix_fraction,
            "node_selection": f"top {max_nodes} nodes by prefix total event activity; deterministic node-id ties",
            "evaluation": "events after the prefix cutoff with both endpoints in the selected node set",
            "direction": "preserved exactly; no reverse events added",
            "groups": f"Louvain on prefix undirected weighted graph, seed {louvain_seed}; six largest communities separate, remainder Other",
            "reddit_sentiment": "all hyperlinks retained as exposure pathways; sentiment recorded but not used as propagation sign",
            "interpretation": "structural community fairness, not protected-attribute fairness",
        },
        "datasets": audits,
    }
    (output_root / "preparation_report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return datasets


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/heldout_communication/raw"))
    parser.add_argument("--out", type=Path, default=Path("experiment/results/posthoc_communication_gpu_30"))
    args = parser.parse_args()
    print(json.dumps(prepare_all(args.raw.resolve(), args.out.resolve()), indent=2))
