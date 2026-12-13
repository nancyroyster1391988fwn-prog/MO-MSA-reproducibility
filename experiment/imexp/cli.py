from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .algorithms import DegreeHeuristic, MOMSA, NSGA2, RandomSearch
from .data import load_group_labels, load_network, structural_groups
from .diffusion import CascadeEvaluator
from .metrics import hypervolume_min, igd_plus, nondominated, normalize_objectives, spacing


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="imexp")
    sub = p.add_subparsers(dest="command", required=True)
    for cmd in ("inspect", "run"):
        q = sub.add_parser(cmd)
        q.add_argument("--data", required=True)
        q.add_argument("--dataset", choices=["email", "college", "contact", "bitcoin"], required=True)
        q.add_argument("--out", required=True)
        q.add_argument("--groups")
        q.add_argument("--probability", type=float, default=0.1)
        q.add_argument("--horizon", type=float)
        if cmd == "run":
            q.add_argument("--population", type=int, default=40)
            q.add_argument("--generations", type=int, default=50)
            q.add_argument("--runs", type=int, default=30)
            q.add_argument("--search-cascades", type=int, default=32)
            q.add_argument("--final-cascades", type=int, default=1000)
            q.add_argument("--budget", type=int, default=20)
            q.add_argument("--seed", type=int, default=2026)
            q.add_argument("--archive-size", type=int, default=100)
    return p


def main() -> None:
    args = parser().parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    net = load_network(args.data, args.dataset, args.probability)
    groups = load_group_labels(args.groups, net) if args.groups else structural_groups(net)
    group_count = int(len(np.unique(groups)))
    metadata = {**net.summary(), "group_count": int(len(np.unique(groups))), "group_source": "file" if args.groups else "structural connected components; proxy only", "probability": args.probability, "horizon": args.horizon}
    if args.command == "inspect":
        (out / "dataset_summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(json.dumps(metadata, indent=2))
        return

    if args.budget < 1 or args.budget > net.n:
        raise ValueError(f"budget must be in [1, {net.n}]")
    fairness_available = group_count >= 2
    metadata["fairness_available"] = fairness_available
    metadata["objective_names"] = ["spread", "negative_seed_count"] + (["jain_group_coverage"] if fairness_available else [])
    records, fronts = [], {}
    for run in range(args.runs):
        run_seed = args.seed + run
        for name, cls in (("MO-MSA", MOMSA), ("NSGA-II", NSGA2), ("Random", RandomSearch), ("Degree", DegreeHeuristic)):
            search_eval = CascadeEvaluator(net, groups, args.search_cascades, run_seed, args.horizon, common_random_numbers=True)
            start = time.perf_counter()
            if name == "Degree":
                front = cls(search_eval, args.budget).run()
            else:
                opt = cls(search_eval, args.population, args.generations, args.budget, run_seed, args.archive_size)
                front = opt.run()
            runtime = time.perf_counter() - start
            final_eval = CascadeEvaluator(net, groups, args.final_cascades, run_seed + 100000, args.horizon, common_random_numbers=True)
            for j, candidate in enumerate(front):
                spread, fair, se, fair_sd = final_eval.evaluate(np.flatnonzero(candidate.genes))
                records.append({"run": run, "algorithm": name, "solution": j, "spread": spread, "spread_se": se,
                                "seed_size": int(candidate.genes.sum()), "fairness_jain": fair if fairness_available else np.nan, "fairness_sd": fair_sd if fairness_available else np.nan,
                                "runtime_seconds": runtime, "algorithm_seed": run_seed,
                                "seed_nodes": ",".join(net.node_ids[i] for i in np.flatnonzero(candidate.genes))})
            fronts[f"{name}_{run}"] = [[float(x) for x in c.fitness] for c in front]
            print(f"run={run + 1}/{args.runs} algorithm={name} archive={len(front)} runtime={runtime:.2f}s", flush=True)
            pd.DataFrame.from_records(records).to_csv(out / "pareto_solutions_partial.csv", index=False)
        (out / "search_fronts_partial.json").write_text(json.dumps(fronts), encoding="utf-8")

    frame = pd.DataFrame.from_records(records)
    frame.to_csv(out / "pareto_solutions.csv", index=False)
    (out / "metadata.json").write_text(json.dumps({**metadata, "arguments": vars(args)}, indent=2), encoding="utf-8")
    (out / "search_fronts.json").write_text(json.dumps(fronts), encoding="utf-8")

    # Pooled reference front and shared objective scaling for comparable indicators.
    raw = np.asarray([[r["spread"], -r["seed_size"]] + ([r["fairness_jain"]] if fairness_available else []) for r in records])
    ref_front = nondominated(raw)
    low, high = np.min(raw, axis=0), np.max(raw, axis=0)
    norm_ref = normalize_objectives(ref_front, low, high)
    ref_min = 1.0 - norm_ref
    reference = np.ones(raw.shape[1]) * 1.1
    summaries = []
    for name in sorted(frame.algorithm.unique()):
        group = frame[frame.algorithm == name]
        for run in sorted(group.run.unique()):
            rows = group[group.run == run]
            columns = ["spread", "seed_size"] + (["fairness_jain"] if fairness_available else [])
            f = rows[columns].to_numpy(float)
            f[:, 1] *= -1
            nf = normalize_objectives(f, low, high)
            minf = 1.0 - nf
            summaries.append({"algorithm": name, "run": int(run), "hv": hypervolume_min(minf, reference),
                              "igd_plus": igd_plus(minf, ref_min), "spacing": spacing(nf),
                              "mean_spread": float(rows.spread.mean()), "mean_seed_size": float(rows.seed_size.mean()),
                              "mean_fairness_jain": float(rows.fairness_jain.mean()), "runtime_seconds": float(rows.runtime_seconds.iloc[0])})
    sm = pd.DataFrame(summaries)
    sm.to_csv(out / "run_metrics.csv", index=False)
    grouped = sm.groupby("algorithm").agg(["mean", "std", "median"])
    grouped.to_csv(out / "summary_metrics.csv")

    # Paired tests compare per-run indicators on the same algorithm seed.
    from scipy.stats import friedmanchisquare, wilcoxon
    tests = []
    metrics_to_test = ["hv", "igd_plus", "spacing", "mean_spread", "mean_seed_size"]
    if fairness_available:
        metrics_to_test.append("mean_fairness_jain")
    for metric in metrics_to_test:
        wide = sm.pivot(index="run", columns="algorithm", values=metric).dropna()
        if wide.shape[0] >= 3 and wide.shape[1] >= 3:
            stat, pvalue = friedmanchisquare(*(wide[c].to_numpy() for c in wide.columns))
            tests.append({"metric": metric, "test": "Friedman", "comparison": "all", "statistic": float(stat), "p_value": float(pvalue), "n": int(wide.shape[0])})
        if wide.shape[0] >= 5:
            names = list(wide.columns)
            raw_pairwise = []
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    try:
                        stat, pvalue = wilcoxon(wide[names[i]], wide[names[j]], zero_method="wilcox", alternative="two-sided")
                    except ValueError:
                        stat, pvalue = 0.0, 1.0
                    raw_pairwise.append((names[i], names[j], float(stat), float(pvalue)))
            order = np.argsort([x[3] for x in raw_pairwise])
            adjusted = [1.0] * len(raw_pairwise)
            running = 0.0
            m = len(raw_pairwise)
            for rank, pos in enumerate(order):
                running = max(running, min(1.0, (m - rank) * raw_pairwise[pos][3]))
                adjusted[pos] = running
            for item, adj in zip(raw_pairwise, adjusted):
                a, b, stat, pvalue = item
                tests.append({"metric": metric, "test": "Wilcoxon-Holm", "comparison": f"{a} vs {b}", "statistic": stat, "p_value": pvalue, "adjusted_p_value": adj, "n": int(wide.shape[0])})
    pd.DataFrame(tests).to_csv(out / "statistical_tests.csv", index=False)
    print(grouped.to_string())


if __name__ == "__main__":
    main()

