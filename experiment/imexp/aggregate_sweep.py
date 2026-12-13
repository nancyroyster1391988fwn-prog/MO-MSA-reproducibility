from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate a multi-budget experiment sweep")
    parser.add_argument("--root", required=True, help="Directory containing budget_* result folders")
    args = parser.parse_args()
    root = Path(args.root)
    frames: list[pd.DataFrame] = []
    metadata: list[dict] = []

    for folder in sorted(root.glob("budget_*"), key=lambda p: int(p.name.split("_")[-1])):
        metrics_path = folder / "run_metrics.csv"
        metadata_path = folder / "metadata.json"
        if not metrics_path.exists() or not metadata_path.exists():
            continue
        budget = int(folder.name.split("_")[-1])
        frame = pd.read_csv(metrics_path)
        frame.insert(0, "budget", budget)
        frames.append(frame)
        item = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata.append({
            "budget": budget,
            "dataset": item.get("dataset"),
            "nodes": item.get("nodes"),
            "events": item.get("events"),
            "runs": item.get("arguments", {}).get("runs"),
            "candidate_proposal_budget": item.get("candidate_proposal_budget"),
            "effective_generations": item.get("effective_generations"),
        })

    if not frames:
        raise SystemExit(f"No completed budget_* results found under {root}")

    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(root / "all_budget_run_metrics.csv", index=False)
    summary = combined.groupby(["budget", "algorithm"]).agg(
        hv_mean=("hv", "mean"), hv_std=("hv", "std"),
        igd_plus_mean=("igd_plus", "mean"), igd_plus_std=("igd_plus", "std"),
        spread_mean=("mean_spread", "mean"), spread_std=("mean_spread", "std"),
        seed_size_mean=("mean_seed_size", "mean"),
        fairness_mean=("mean_fairness_jain", "mean"),
        runtime_mean=("runtime_seconds", "mean"),
        proposals_mean=("candidate_proposals", "mean"),
        unique_evaluations_mean=("unique_search_evaluations", "mean"),
    ).reset_index()
    summary.to_csv(root / "all_budget_summary.csv", index=False)
    (root / "sweep_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
