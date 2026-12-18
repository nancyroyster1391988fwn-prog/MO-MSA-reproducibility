"""CUDA temporal cascade evaluator and GPU experiment driver.

Events are sorted by time and processed in chunks. Repeated minimum-time
relaxation computes temporal reachability, including earlier activation updates.
This is a temporal independent-cascade (TIC) model, not temporal LT.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import friedmanchisquare, wilcoxon

from .algorithms import (DegreeHeuristic, MOMSA, MOMSA2, MOMSA3, MOMSA4, MOMSA5,
                         MOMSA5NoHybridInit, MOMSA5NoCoverageSwap,
                         MOMSA5NoLayeredSelection, MOMSA6,
                         MOMSA6NoTemporalAnchors, MOMSA6NoCoverageSwap,
                         MOMSA3NoTemporalPrior,
                         MOMSA3NoGroupInit, MOMSA3NoGroupRepair, MOMSA3NoSparseLeader,
                         MOMSA3NoPersistentArchive, NSGA2, RandomSearch, environmental_selection)
from .data import load_group_labels, load_network, structural_groups
from .metrics import hypervolume_min, igd_plus, nondominated, normalize_objectives, spacing
from .pymoo_baselines import MOEADBinary, SPEA2Binary, NSGA3Binary
from .domain_baselines import (CEAFIMMultiobjective, SetMOGWOMultiobjective,
                               FIMMOGAPlusMultiobjective, NAMSAMultiobjective,
                               FIMMWelfareMultiobjective)


class CUDACascadeEvaluator:
    def __init__(self, network, groups, cascades, seed, device="cuda", common_random_numbers=False):
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
        self.network = network
        self.device = torch.device(device)
        self.cascades = int(cascades)
        self.seed = int(seed)
        self.common_random_numbers = common_random_numbers
        keep = network.rating >= 0
        source, target = network.source[keep], network.target[keep]
        event_time, probability = network.time[keep], network.probability[keep]
        order = np.lexsort((target, source, event_time))
        self.src = torch.as_tensor(source[order], dtype=torch.long, device=self.device)
        self.dst = torch.as_tensor(target[order], dtype=torch.long, device=self.device)
        self.times = torch.as_tensor(event_time[order], dtype=torch.float64, device=self.device)
        self.probs = torch.as_tensor(probability[order], dtype=torch.float32, device=self.device)
        g = np.asarray(groups, dtype=object)
        _, inv = np.unique(g, return_inverse=True)
        self.group_index = torch.as_tensor(inv, dtype=torch.long, device=self.device)
        self.group_count = int(inv.max()) + 1
        self.group_sizes = torch.bincount(self.group_index, minlength=self.group_count).float()
        self.fairness_available = self.group_count >= 2
        self.last_min_group_reach = float("nan")
        self.last_group_coverage_gap = float("nan")
        self.n = network.n
        self.chunk_size = 32768

    @torch.no_grad()
    def evaluate(self, seeds: np.ndarray, cascades: int | None = None):
        reps = int(cascades or self.cascades)
        gen = torch.Generator(device=self.device)
        gen.manual_seed(self.seed)
        active_time = torch.full((reps, self.n), float("inf"), dtype=torch.float64, device=self.device)
        seed_idx = torch.as_tensor(np.unique(seeds), dtype=torch.long, device=self.device)
        if seed_idx.numel() == 0:
            return 0.0, float("nan"), 0.0, 0.0
        active_time[:, seed_idx] = float(self.network.time.min()) - 1.0
        # Sample one live/dead state per event and cascade, then relax temporal paths.
        edge_count = self.src.numel()
        live = torch.empty((reps, edge_count), dtype=torch.bool, device=self.device)
        for left in range(0, edge_count, self.chunk_size):
            right = min(left + self.chunk_size, edge_count)
            draws = torch.rand((reps, right - left), device=self.device, generator=gen)
            live[:, left:right] = draws < self.probs[left:right].unsqueeze(0)
        for _ in range(self.n):
            previous_times = active_time.clone()
            for left in range(0, edge_count, self.chunk_size):
                right = min(left + self.chunk_size, edge_count)
                src = self.src[left:right]
                dst = self.dst[left:right]
                ts = self.times[left:right].unsqueeze(0)
                source_active = active_time[:, src]
                eligible = source_active < ts
                activate = eligible & live[:, left:right]
                candidates = torch.where(activate, ts.expand(reps, -1), torch.full_like(ts.expand(reps, -1), float("inf")))
                active_time.scatter_reduce_(1, dst.unsqueeze(0).expand(reps, -1), candidates, reduce="amin", include_self=True)
            # Counts can stay unchanged while activation times improve. Those
            # improvements may unlock downstream events in a later pass.
            if torch.equal(active_time, previous_times):
                break
        active = torch.isfinite(active_time)
        spread = active.sum(dim=1).float()
        if self.fairness_available:
            counts = torch.zeros((reps, self.group_count), device=self.device)
            for k in range(self.group_count):
                counts[:, k] = active[:, self.group_index == k].sum(dim=1)
            rates = counts / self.group_sizes.clamp_min(1.0)
            self.last_group_mean_rates = rates.mean(dim=0).cpu().numpy()
            self.last_max_group_reach = float(rates.max(dim=1).values.mean().item())
            fairness = rates.sum(dim=1).square() / (self.group_count * rates.square().sum(dim=1)).clamp_min(1e-12)
            fair_mean = float(fairness.mean().item())
            fair_sd = float(fairness.std(unbiased=True).item()) if reps > 1 else 0.0
            self.last_min_group_reach = float(rates.min(dim=1).values.mean().item())
            self.last_group_coverage_gap = float((rates.max(dim=1).values - rates.min(dim=1).values).mean().item())
        else:
            fair_mean, fair_sd = float("nan"), float("nan")
            self.last_min_group_reach = float("nan")
            self.last_group_coverage_gap = float("nan")
        se = float((spread.std(unbiased=True) / reps**0.5).item()) if reps > 1 else 0.0
        return float(spread.mean().item()), fair_mean, se, fair_sd


def run(args):
    if args.evaluation_budget < 2 * args.population or args.evaluation_budget % args.population:
        raise ValueError("evaluation-budget must be a multiple of population and at least 2 * population")
    net = load_network(args.data, args.dataset, args.probability)
    groups = load_group_labels(args.groups, net) if args.groups else structural_groups(net)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    fairness = len(np.unique(groups)) >= 2
    effective_generations = (args.evaluation_budget // args.population) - 1
    metadata = {**net.summary(), "device": args.device, "torch": torch.__version__, "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "fairness_available": fairness, "objective_names": ["spread", "negative_seed_count"] + (["jain_group_coverage"] if fairness else []),
                "diffusion_model": "directed temporal independent cascade; one Bernoulli transmission attempt per event; activation requires source_active_time < event_time; repeated events are independent retries",
                "diffusion_implementation_version": "temporal_min_time_relaxation_v2",
                "bitcoin_edge_policy": "rating >= 0 events only; probability=clip(rating/10,0,1); negative-rating events excluded",
                "group_source": "provided labels" if args.groups else "undirected connected components with components smaller than 5 merged as other; proxy only",
                "candidate_proposal_budget": None if getattr(args,'unique_budget',False) else args.evaluation_budget,
                "unique_evaluation_limit": args.evaluation_budget if getattr(args,'unique_budget',False) else None,
                "reporting_archive": "nondominated all evaluated candidates, capped" if getattr(args,'unique_budget',False) else "native algorithm archive",
                "unique_budget_stagnation_policy": "stop after 50 times unique limit proposals; no random top-up; record incomplete status",
                "effective_generations": effective_generations,
                "algorithms": args.algorithms, "arguments": vars(args)}
    metadata['source_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}
    metadata['data_sha256']=hashlib.sha256(Path(args.data).read_bytes()).hexdigest()
    if args.groups:
        metadata['groups_sha256']=hashlib.sha256(Path(args.groups).read_bytes()).hexdigest()
    metadata['package_versions']={}
    for package in ['numpy','scipy','torch','pymoo','networkx']:
        try: metadata['package_versions'][package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: pass
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    records, fronts = [], {}
    for run_id in range(args.runs):
        seed = args.seed + run_id
        available = {"MO-MSA-v5": MOMSA5,
                     "MO-MSA-v6": MOMSA6,
                     "Abl-v6-NoTemporalAnchors": MOMSA6NoTemporalAnchors,
                     "Abl-v6-NoCoverageSwap": MOMSA6NoCoverageSwap,
                     "Abl-v5-NoHybridInit": MOMSA5NoHybridInit,
                     "Abl-v5-NoCoverageSwap": MOMSA5NoCoverageSwap,
                     "Abl-v5-NoLayeredSelection": MOMSA5NoLayeredSelection,
                     "MO-MSA-v4": MOMSA4, "MO-MSA-v3": MOMSA3, "Abl-NoTemporal": MOMSA3NoTemporalPrior,
                     "Abl-NoGroupInit": MOMSA3NoGroupInit, "Abl-NoGroupRepair": MOMSA3NoGroupRepair,
                     "Abl-NoSparseLeader": MOMSA3NoSparseLeader, "Abl-NoArchive": MOMSA3NoPersistentArchive,
                     "MO-MSA-v2": MOMSA2, "MO-MSA-v1": MOMSA, "NSGA-II": NSGA2,
                     "Random": RandomSearch, "Degree": DegreeHeuristic,
                     "MOEA/D": MOEADBinary, "SPEA2": SPEA2Binary, "NSGA-III": NSGA3Binary,
                     "CEA-FIM-MO-TIC": CEAFIMMultiobjective, "SetMOGWO-MO-TIC": SetMOGWOMultiobjective,
                     "FIMMOGA++-MO-TIC": FIMMOGAPlusMultiobjective, "NAMSA-MO-TIC": NAMSAMultiobjective}
        available["FIMM-Welfare-MO-TIC"] = FIMMWelfareMultiobjective
        for name in args.algorithms:
            cls = available[name]
            evaluator = CUDACascadeEvaluator(net, groups, args.search_cascades, seed, args.device, True)
            # Algorithms call evaluator.evaluate; this class has the same interface as CPU evaluator.
            start = time.perf_counter()
            if name == "Degree":
                opt = cls(evaluator, args.budget)
                front = opt.run()
            else:
                # Equal candidate-evaluation budget for all evolutionary methods.
                opt = cls(evaluator, args.population, effective_generations, args.budget, seed, args.archive_size)
                if getattr(args, 'unique_budget', False):
                    from .baseline_protocol import run_unique_budget
                    front = run_unique_budget(opt, args.evaluation_budget)
                else:
                    front = opt.run()
            proposal_count = int(opt.proposal_count)
            unique_evaluations = int(len(opt.cache))
            runtime = time.perf_counter() - start
            validation_front = environmental_selection(front, args.validation_front_size)
            final_eval = CUDACascadeEvaluator(net, groups, args.final_cascades, seed + 100000, args.device, True)
            for j, candidate in enumerate(validation_front):
                spread, fair, se, fair_sd = final_eval.evaluate(np.flatnonzero(candidate.genes))
                records.append({"run": run_id, "algorithm": name, "solution": j, "spread": spread, "spread_se": se,
                                "seed_size": int(candidate.genes.sum()), "fairness_jain": fair if fairness else np.nan, "fairness_sd": fair_sd if fairness else np.nan,
                                "min_group_reach": final_eval.last_min_group_reach,
                                "group_coverage_gap": final_eval.last_group_coverage_gap,
                                "runtime_seconds": runtime, "algorithm_seed": seed, "candidate_proposals": proposal_count,
                                "unique_search_evaluations": unique_evaluations,
                                "search_budget_status": getattr(opt,'budget_status','candidate_budget_or_heuristic'),
                                "seed_nodes": ",".join(net.node_ids[i] for i in np.flatnonzero(candidate.genes))})
            fronts[f"{name}_{run_id}"] = [[float(x) for x in c.fitness] for c in front]
            pd.DataFrame.from_records(records).to_csv(out / "pareto_solutions_partial.csv", index=False)
            print(f"run={run_id + 1}/{args.runs} algorithm={name} archive={len(front)} "
                  f"proposals={proposal_count} unique_evals={unique_evaluations} runtime={runtime:.2f}s", flush=True)
    frame = pd.DataFrame.from_records(records)
    best_at_size = frame.groupby(["run", "seed_size"])["spread"].transform("max")
    frame["empirical_spread_loss_at_seed_size"] = np.maximum(0.0, (best_at_size - frame["spread"]) / best_at_size.clip(lower=1e-12))
    frame.to_csv(out / "pareto_solutions.csv", index=False)
    (out / "search_fronts.json").write_text(json.dumps(fronts), encoding="utf-8")
    raw = np.asarray([[r["spread"], -r["seed_size"]] + ([r["fairness_jain"]] if fairness else []) for r in records])
    ref_front = nondominated(raw); low, high = raw.min(0), raw.max(0); norm_ref = normalize_objectives(ref_front, low, high); ref_min = 1 - norm_ref
    ref = np.ones(raw.shape[1]) * 1.1; summaries = []
    for name in sorted(frame.algorithm.unique()):
        for run_id in sorted(frame.loc[frame.algorithm == name, "run"].unique()):
            rows = frame[(frame.algorithm == name) & (frame.run == run_id)]
            f = rows[["spread", "seed_size"] + (["fairness_jain"] if fairness else [])].to_numpy(float); f[:, 1] *= -1
            nf = normalize_objectives(f, low, high); summaries.append({"algorithm": name, "run": int(run_id), "hv": hypervolume_min(1 - nf, ref), "igd_plus": igd_plus(1 - nf, ref_min), "spacing": spacing(nf), "mean_spread": rows.spread.mean(), "mean_seed_size": rows.seed_size.mean(), "mean_fairness_jain": rows.fairness_jain.mean() if fairness else np.nan, "mean_min_group_reach": rows.min_group_reach.mean(), "mean_group_coverage_gap": rows.group_coverage_gap.mean(), "mean_empirical_spread_loss_at_seed_size": rows.empirical_spread_loss_at_seed_size.mean(), "runtime_seconds": rows.runtime_seconds.iloc[0], "candidate_proposals": int(rows.candidate_proposals.iloc[0]), "unique_search_evaluations": int(rows.unique_search_evaluations.iloc[0])})
    sm = pd.DataFrame(summaries); sm.to_csv(out / "run_metrics.csv", index=False); sm.groupby("algorithm").agg(["mean", "std", "median"]).to_csv(out / "summary_metrics.csv")
    tests = []
    metrics_to_test = ["hv", "igd_plus", "spacing", "mean_spread", "mean_seed_size"]
    if fairness:
        metrics_to_test.extend(["mean_fairness_jain", "mean_min_group_reach", "mean_group_coverage_gap", "mean_empirical_spread_loss_at_seed_size"])
    for metric in metrics_to_test:
        wide = sm.pivot(index="run", columns="algorithm", values=metric).dropna()
        if wide.shape[0] >= 3 and wide.shape[1] >= 3:
            stat, pvalue = friedmanchisquare(*(wide[c].to_numpy() for c in wide.columns))
            tests.append({"metric": metric, "test": "Friedman", "comparison": "all", "statistic": float(stat), "p_value": float(pvalue), "n": int(wide.shape[0])})
        if wide.shape[0] >= 5:
            names = list(wide.columns); pairs = []
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    try: stat, pvalue = wilcoxon(wide[names[i]], wide[names[j]], zero_method="wilcox")
                    except ValueError: stat, pvalue = 0.0, 1.0
                    first, second = wide[names[i]].to_numpy(float), wide[names[j]].to_numpy(float)
                    delta = first - second
                    wins = int(np.sum(delta > 0)); ties = int(np.sum(delta == 0))
                    paired_a12 = (wins + 0.5 * ties) / len(delta)
                    paired_delta = 2.0 * paired_a12 - 1.0
                    rng = np.random.default_rng(args.seed + sum(map(ord, metric + names[i] + names[j])))
                    bootstrap = np.mean(delta[rng.integers(0, len(delta), size=(5000, len(delta)))], axis=1)
                    ci_low, ci_high = np.quantile(bootstrap, [0.025, 0.975])
                    pairs.append((names[i], names[j], float(stat), float(pvalue), paired_a12,
                                  paired_delta, float(delta.mean()), float(ci_low), float(ci_high)))
            order = np.argsort([x[3] for x in pairs]); adjusted = [1.0] * len(pairs); running = 0.0
            for rank, pos in enumerate(order):
                running = max(running, min(1.0, (len(pairs) - rank) * pairs[pos][3])); adjusted[pos] = running
            for (a, b, stat, pvalue, a12, paired_delta, mean_diff, ci_low, ci_high), adj in zip(pairs, adjusted):
                tests.append({"metric": metric, "test": "Wilcoxon-Holm", "comparison": f"{a} vs {b}", "statistic": stat, "p_value": pvalue, "adjusted_p_value": adj, "paired_A12": a12, "paired_dominance_delta": paired_delta, "mean_paired_difference": mean_diff, "bootstrap_ci_low": ci_low, "bootstrap_ci_high": ci_high, "n": int(wide.shape[0])})
    pd.DataFrame(tests).to_csv(out / "statistical_tests.csv", index=False)


def main():
    p = argparse.ArgumentParser(description="CUDA temporal influence maximization")
    p.add_argument("--data", required=True); p.add_argument("--dataset", choices=["email", "college", "contact", "bitcoin", "mathoverflow", "sbm"], required=True); p.add_argument("--out", required=True)
    p.add_argument("--algorithms", nargs="+", choices=["MOEA/D", "SPEA2", "NSGA-III", "CEA-FIM-MO-TIC", "SetMOGWO-MO-TIC", "FIMMOGA++-MO-TIC", "NAMSA-MO-TIC", "FIMM-Welfare-MO-TIC", "MO-MSA-v6", "Abl-v6-NoTemporalAnchors", "Abl-v6-NoCoverageSwap", "MO-MSA-v5", "Abl-v5-NoHybridInit", "Abl-v5-NoCoverageSwap", "Abl-v5-NoLayeredSelection", "MO-MSA-v4", "MO-MSA-v3", "Abl-NoTemporal", "Abl-NoGroupInit", "Abl-NoGroupRepair", "Abl-NoSparseLeader", "Abl-NoArchive", "MO-MSA-v2", "MO-MSA-v1", "NSGA-II", "Random", "Degree"], default=["MO-MSA-v3", "MO-MSA-v2", "NSGA-II", "Random", "Degree"])
    p.add_argument("--groups"); p.add_argument("--device", default="cuda"); p.add_argument("--probability", type=float, default=.1); p.add_argument("--population", type=int, default=32); p.add_argument("--generations", type=int, default=40); p.add_argument("--evaluation-budget", type=int, default=1280); p.add_argument("--runs", type=int, default=30); p.add_argument("--search-cascades", type=int, default=32); p.add_argument("--final-cascades", type=int, default=1000); p.add_argument("--validation-front-size", type=int, default=20); p.add_argument("--budget", type=int, default=20); p.add_argument("--archive-size", type=int, default=60); p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--unique-budget", action="store_true", help="Equal expensive evaluations and common archive of all evaluated candidates")
    args = p.parse_args(); run(args)


if __name__ == "__main__": main()

