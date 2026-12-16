"""Reproduce the paper's paired, pre-mutation crossover diagnostics."""
import argparse
import csv
import json
from collections import defaultdict
from itertools import combinations
from math import comb
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parent / "results"
GROUPS = {
    "runs/sbm_30": {
        "Balanced": "sbm_4groups_balanced",
        "Imbalanced": "sbm_4groups_imbalanced",
        "Temporal": "sbm_6groups_temporal_heterogeneous",
        "Moderate": "sbm_6groups_moderate_imbalance",
        "Extreme": "sbm_6groups_extreme_imbalance",
    },
    "mathoverflow_replacement_gpu_30": {"MathOverflow": "mathoverflow"},
    "posthoc_communication_gpu_30": {
        "AskUbuntu": "askubuntu", "SuperUser": "superuser",
        "Reddit": "reddit_hyperlinks_body",
    },
}
FIELDS = ("network", "run", "pairs", "nd_sizes", "bit_pct", "set_pct",
          "bit_new_pct", "set_new_pct")


def verify():
    """Check the minimum mass and equality condition using integer counts."""
    count = 0
    for a, b in combinations(range(1, 21), 2):
        for c in range(a + 1):
            d = a + b - 2*c
            masses = [comb(d, k-c) for k in range(a, b+1)]
            bound = (b-a+1) * min(masses)
            if not (min(masses) == masses[0] == masses[-1] and bound <= 2**d
                    and (bound == 2**d) == (a == c and b == a+1)):
                raise ArithmeticError((a, b, c))
            count += 1
    return count


def probabilities(small, large, layer):
    """Low endpoint mass for bit and set crossover, then both outside the archive."""
    a, b = len(small), len(large)
    if not 1 <= a < b <= 20:
        raise ValueError("Expected increasing parent sizes between 1 and 20")
    common, union = small & large, small | large
    d = len(union) - len(common)
    options = comb(d, a-len(common))
    old = sum(common <= z <= union for z in layer)
    return (options / 2**d, 1 / (b-a+1), (options-old) / 2**d,
            (options-old) / options / (b-a+1))


def audit(path, name, dataset, run):
    job = json.loads(path.read_bytes())
    expected = {"algorithm": "MO-MSA-v3", "run": run, "status": "complete",
                "unique_evaluations": 336}
    if (any(job.get(k) != v for k, v in expected.items())
            or job.get("dataset", dataset) != dataset):
        raise ValueError(f"Unexpected job metadata in {path}")
    front = [frozenset(x["seed_nodes"]) for x in job["search_front"]]
    if len(set(front)) != len(front):
        raise ValueError(f"Duplicate archived sets in {path}")
    layers = defaultdict(list)
    for x in front:
        layers[len(x)].append(x)
    stats = [probabilities(x, y, layers[len(x)])
             for x, y in combinations(sorted(front, key=len), 2) if len(x) < len(y)]
    points = [(v["spread"], -v["seed_size"], v["fairness"]) for v in job["solutions"]]
    if not stats or not points:
        raise ValueError(f"Missing unequal-size pairs or validation points in {path}")
    sizes = {-p[1] for p in points if not any(
        p != q and all(x <= y for x, y in zip(p, q)) for q in points)}
    return [name, run, len(stats), len(sizes), *[100*mean(col) for col in zip(*stats)]]


def summarize(root, out):
    rows, lines = [], []
    for batch, networks in GROUPS.items():
        folder = root / batch
        if batch == "runs/sbm_30" and not folder.exists():
            folder = root / "comprehensive_mo_30"  # manuscript input bundle
        for name, dataset in networks.items():
            jobs = folder / "jobs" / dataset
            group = [audit(jobs / f"{i:02d}_MO-MSA-v3.json", name, dataset, i)
                     for i in range(30)]
            rows.extend(group)
            values = [mean(col) for col in list(zip(*group))[3:]]
            line = " & ".join([name, f"{sum(r[2] for r in group):,}",
                               *[f"{v:.2f}" for v in values]])
            lines.append(line + r" \\")
            print(line)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "cardinality_runs.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        writer.writerows(rows)
    (out / "cardinality_rows.tex").write_text(
        "\n".join(lines) + "\n" + r"\bottomrule" + "\n", encoding="utf8")
    print("Pairs:", sum(r[2] for r in rows))
    for field, col in zip(FIELDS[3:], list(zip(*rows))[3:]):
        print(f"{field} = {mean(col):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=RESULTS)
    parser.add_argument("--out", type=Path, default=RESULTS / "runs/cardinality")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    print("Exact parameter checks:", verify())
    if not args.verify_only:
        summarize(args.root, args.out)
