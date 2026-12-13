"""Prepare nested 10K/100K/1M scalability samples from large SNAP streams."""

from __future__ import annotations

import argparse
from array import array
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


SPECS = [
    {
        "name": "WikiTalk",
        "file": "wiki-talk-temporal.txt.gz",
        "url": "https://snap.stanford.edu/data/wiki-talk-temporal.html",
        "official_nodes": 1_140_149,
        "official_events": 7_833_140,
    },
    {
        "name": "StackOverflow-A2Q",
        "file": "sx-stackoverflow-a2q.txt.gz",
        "url": "https://snap.stanford.edu/data/sx-stackoverflow.html",
        "official_nodes": 2_464_606,
        "official_events": 17_823_525,
    },
]
SIZES = [10_000, 100_000, 1_000_000]
EVENTS_PER_NODE = 4
GROUPS = 8
HASH_DENOMINATOR = 1 << 64


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def iter_events(path: Path):
    """Yield line number, source, target, timestamp from a SNAP triple file."""
    with gzip.open(path, "rb") as stream:
        for line_number, raw in enumerate(stream, 1):
            if not raw or raw.startswith(b"#"):
                continue
            fields = raw.split()
            if len(fields) != 3:
                raise ValueError(f"{path}:{line_number}: expected source target timestamp")
            source, target, timestamp = map(int, fields)
            if source != target:
                yield line_number, source, target, timestamp


def keep_event(line_number: int, threshold: int) -> bool:
    # SplitMix64 finalizer: deterministic, fast, and independent of Python hash.
    value = (line_number + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    value ^= value >> 31
    return value < threshold


def prepare_one(
    spec: dict,
    raw_root: Path,
    out: Path,
    sizes: list[int] | tuple[int, ...] | None = None,
) -> tuple[list[dict], dict]:
    levels = list(SIZES if sizes is None else sizes)
    if not levels or any(size <= 0 for size in levels):
        raise ValueError("sizes must contain positive node counts")
    if levels != sorted(set(levels)):
        raise ValueError("sizes must be strictly increasing and unique")
    raw = raw_root / spec["file"]
    if not raw.is_file():
        raise FileNotFoundError(raw)

    print(f"[{spec['name']}] pass 1/3: counting node activity", flush=True)
    activity: Counter[int] = Counter()
    valid_events = 0
    time_min, time_max = None, None
    for _, source, target, timestamp in iter_events(raw):
        activity[source] += 1
        activity[target] += 1
        valid_events += 1
        time_min = timestamp if time_min is None else min(time_min, timestamp)
        time_max = timestamp if time_max is None else max(time_max, timestamp)
    if len(activity) < max(levels):
        raise ValueError(f"{spec['name']} has only {len(activity)} parsed nodes")

    ranked = sorted(activity, key=lambda node: (-activity[node], node))[: max(levels)]
    selected = {size: set(ranked[:size]) for size in levels}
    induced_counts = {size: 0 for size in levels}
    covered_nodes = {size: set() for size in levels}
    coverage_lines = {size: set() for size in levels}
    print(f"[{spec['name']}] pass 2/3: counting induced events", flush=True)
    for line_number, source, target, _ in iter_events(raw):
        for size in levels:
            if source in selected[size] and target in selected[size]:
                induced_counts[size] += 1
                if source not in covered_nodes[size] or target not in covered_nodes[size]:
                    coverage_lines[size].add(line_number)
                    covered_nodes[size].add(source)
                    covered_nodes[size].add(target)

    thresholds = {
        size: min(HASH_DENOMINATOR, int(HASH_DENOMINATOR * min(1.0,
            max(0, EVENTS_PER_NODE * size - len(coverage_lines[size]))
            / max(1, induced_counts[size] - len(coverage_lines[size]))
        ))) for size in levels
    }
    buffers = {
        size: {"source": array("q"), "target": array("q"), "time": array("q")}
        for size in levels
    }
    print(f"[{spec['name']}] pass 3/3: deterministic event sampling", flush=True)
    for line_number, source, target, timestamp in iter_events(raw):
        for size in levels:
            if (source in selected[size] and target in selected[size]
                    and (line_number in coverage_lines[size]
                         or keep_event(line_number, thresholds[size]))):
                buffers[size]["source"].append(source)
                buffers[size]["target"].append(target)
                buffers[size]["time"].append(timestamp)

    raw_digest = sha256(raw)
    datasets, level_audits = [], []
    for size in levels:
        node_ids = np.sort(np.asarray(ranked[:size], dtype=np.int64))
        source_raw = np.frombuffer(buffers[size]["source"], dtype=np.int64)
        target_raw = np.frombuffer(buffers[size]["target"], dtype=np.int64)
        timestamp = np.frombuffer(buffers[size]["time"], dtype=np.int64)
        order = np.argsort(timestamp, kind="stable")
        source = np.searchsorted(node_ids, source_raw[order]).astype(np.int64)
        target = np.searchsorted(node_ids, target_raw[order]).astype(np.int64)
        time = timestamp[order].astype(np.float64)

        # Eight balanced activity strata; labels are evaluation strata, not
        # demographic attributes or topology-derived social communities.
        activity_order = np.asarray(ranked[:size], dtype=np.int64)
        positions = np.searchsorted(node_ids, activity_order)
        groups = np.empty(size, dtype=np.int64)
        groups[positions] = np.minimum(GROUPS - 1, np.arange(size) * GROUPS // size)
        used = np.bincount(np.concatenate([source, target]), minlength=size) > 0

        slug = spec["name"].lower().replace("-", "_")
        relative = f"inputs/{slug}_{size}.npz"
        destination = out / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            destination,
            node_ids=node_ids,
            source=source,
            target=target,
            time=time,
            probability=np.full(len(source), 0.03, dtype=np.float32),
            rating=np.zeros(len(source), dtype=np.float32),
            groups=groups,
        )
        dataset = {
            "name": f"{spec['name']}-{size // 1000}K" if size < 1_000_000 else f"{spec['name']}-1M",
            "family": spec["name"],
            "kind": "large_real_temporal_scalability",
            "prepared": relative,
            "nodes": size,
            "events": len(source),
            "active_nodes_after_event_sampling": int(used.sum()),
            "isolated_selected_nodes": int((~used).sum()),
            "group_labels": [f"Activity-Q{i + 1}" for i in range(GROUPS)],
            "group_sizes": np.bincount(groups, minlength=GROUPS).tolist(),
            "calibrated_probability": 0.03,
            "prepared_sha256": sha256(destination),
            "raw_file": raw.name,
            "raw_sha256": raw_digest,
            "source_url": spec["url"],
        }
        datasets.append(dataset)
        level_audits.append({
            "target_nodes": size,
            "induced_events_before_sampling": induced_counts[size],
            "retained_events": len(source),
            "sampling_fraction": thresholds[size] / HASH_DENOMINATOR,
            "mandatory_node_coverage_events": len(coverage_lines[size]),
            "nodes_with_at_least_one_induced_event": len(covered_nodes[size]),
            "active_nodes_after_sampling": int(used.sum()),
            "isolated_selected_nodes": int((~used).sum()),
        })

    audit = {
        "dataset": spec["name"],
        "source_url": spec["url"],
        "official_nodes": spec["official_nodes"],
        "official_events": spec["official_events"],
        "parsed_nodes": len(activity),
        "parsed_non_self_events": valid_events,
        "time_min": time_min,
        "time_max": time_max,
        "raw_file": raw.name,
        "raw_bytes": raw.stat().st_size,
        "raw_sha256": raw_digest,
        "levels": level_audits,
    }
    return datasets, audit


def prepare_all(raw: Path, out: Path) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    datasets, audits = [], []
    for spec in SPECS:
        family_datasets, audit = prepare_one(spec, raw, out)
        datasets.extend(family_datasets)
        audits.append(audit)
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "design": "nested activity-ranked real temporal scalability samples",
        "node_levels": SIZES,
        "maximum_events_per_level": "approximately 4n via deterministic SplitMix64 line sampling",
        "groups": "eight balanced node-activity strata; evaluation proxy only",
        "probability": 0.03,
        "scope": "runtime/memory/quality stability under scale; not protected-attribute fairness evidence",
        "families": audits,
    }
    (out / "preparation_report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    (out / "datasets.json").write_text(
        json.dumps(datasets, indent=2, allow_nan=False), encoding="utf-8"
    )
    return datasets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/large_temporal"))
    parser.add_argument("--out", type=Path,
                        default=Path("experiment/results/large_real_scalability_gpu"))
    args = parser.parse_args()
    datasets = prepare_all(args.raw, args.out)
    print(json.dumps(datasets, indent=2))


if __name__ == "__main__":
    main()
