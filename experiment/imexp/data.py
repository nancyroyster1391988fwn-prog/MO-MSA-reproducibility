from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass
class TemporalNetwork:
    node_ids: list[str]
    source: np.ndarray
    target: np.ndarray
    time: np.ndarray
    probability: np.ndarray
    rating: np.ndarray
    dataset: str

    @property
    def n(self) -> int:
        return len(self.node_ids)

    @property
    def m(self) -> int:
        return len(self.source)

    def summary(self) -> dict:
        return {
            "dataset": self.dataset,
            "nodes": self.n,
            "events": self.m,
            "time_min": float(self.time.min()) if self.m else None,
            "time_max": float(self.time.max()) if self.m else None,
            "positive_events": int(np.sum(self.rating >= 0)),
            "negative_events": int(np.sum(self.rating < 0)),
        }


def _timestamp(value: str) -> float:
    value = value.strip().strip('"')
    try:
        return float(value)
    except ValueError:
        pass
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return float("nan")


def load_network(path: str | Path, dataset: str, base_probability: float = 0.1) -> TemporalNetwork:
    """Load temporal edge lists while preserving directed event order."""
    path = Path(path)
    rows: list[tuple[str, str, float, float]] = []
    dataset = dataset.lower()

    with path.open("r", encoding="utf-8-sig", errors="replace") as stream:
        for line_no, raw in enumerate(stream, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if dataset == "contact" and line.startswith("{"):
                try:
                    meta = json.loads(line)
                    if "time" in meta:
                        rows.append(("__meta__", "__meta__", _timestamp(meta["time"]), 0.0))
                except (json.JSONDecodeError, TypeError):
                    pass
                continue
            if dataset == "contact" and "{" in line:
                # Contact-primary-school stores endpoints before a JSON time object.
                endpoints, metadata = line.split("{", 1)
                fields = re.split(r"[\s,]+", endpoints.strip())
                try:
                    meta = json.loads("{" + metadata)
                    ts = _timestamp(meta["time"])
                except (json.JSONDecodeError, KeyError, TypeError):
                    continue
                if len(fields) >= 2 and np.isfinite(ts):
                    rows.append((fields[0], fields[1], ts, 0.0))
                continue
            fields = re.split(r"[\s,]+", line)
            if len(fields) < 3:
                continue
            if dataset == "bitcoin":
                if len(fields) < 4:
                    continue
                u, v = fields[0], fields[1]
                try:
                    rating, ts = float(fields[2]), _timestamp(fields[3])
                except ValueError:
                    continue
            else:
                u, v = fields[0], fields[1]
                ts = _timestamp(fields[2])
                rating = 0.0
            if np.isfinite(ts):
                rows.append((u, v, ts, rating))

    rows = [r for r in rows if r[0] != "__meta__"]
    if not rows:
        raise ValueError(f"No valid edge events parsed from {path} as {dataset}")

    ids = sorted({r[0] for r in rows} | {r[1] for r in rows}, key=lambda x: (not x.isdigit(), int(x) if x.isdigit() else x))
    index = {node: i for i, node in enumerate(ids)}
    arr = np.asarray([(index[u], index[v], t, rating) for u, v, t, rating in rows], dtype=float)
    order = np.lexsort((arr[:, 1], arr[:, 0], arr[:, 2]))
    arr = arr[order]

    if dataset == "bitcoin":
        probs = np.clip(arr[:, 3] / 10.0, 0.0, 1.0)
        # Signed propagation is intentionally not inferred from ratings.
    else:
        probs = np.full(len(arr), base_probability, dtype=float)
    return TemporalNetwork(ids, arr[:, 0].astype(np.int64), arr[:, 1].astype(np.int64), arr[:, 2], probs, arr[:, 3], dataset)


def load_group_labels(path: str | Path, network: TemporalNetwork) -> np.ndarray:
    mapping: dict[str, str] = {}
    with Path(path).open("r", encoding="utf-8-sig") as f:
        for row in csv.reader(f):
            if len(row) >= 2 and row[0].strip().lower() not in {"node", "node_id"}:
                mapping[row[0].strip()] = row[1].strip()
    return np.asarray([mapping.get(node, "unlabeled") for node in network.node_ids], dtype=object)


def structural_groups(network: TemporalNetwork, minimum_size: int = 5) -> np.ndarray:
    """Connected components of the undirected interaction graph; tiny groups merge."""
    parent = np.arange(network.n)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return int(x)

    for u, v in zip(network.source, network.target):
        a, b = find(int(u)), find(int(v))
        if a != b:
            parent[b] = a
    roots = np.asarray([find(i) for i in range(network.n)])
    counts = Counter(roots.tolist())
    return np.asarray([str(root) if counts[root] >= minimum_size else "other" for root in roots], dtype=object)


def adjacency(network: TemporalNetwork, horizon: float | None = None, positive_only: bool = True):
    keep = np.ones(network.m, dtype=bool)
    if positive_only:
        keep &= network.rating >= 0
    if horizon is not None:
        keep &= network.time <= network.time.min() + horizon
    outgoing: list[list[tuple[int, float, float]]] = [[] for _ in range(network.n)]
    for u, v, t, p in zip(network.source[keep], network.target[keep], network.time[keep], network.probability[keep]):
        outgoing[int(u)].append((int(v), float(t), float(p)))
    return outgoing

