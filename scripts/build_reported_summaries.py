"""Rebuild cross-dataset ranks from released run-level metric tables."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SUMMARY_ROOT = ROOT / "experiment" / "results" / "reported" / "main_sbm_30" / "summaries"


def main() -> None:
    frames = []
    for metrics_path in sorted(SUMMARY_ROOT.glob("*/run_metrics.csv")):
        frame = pd.read_csv(metrics_path)
        means = frame.groupby("algorithm", as_index=False)[["hv", "igd_plus"]].mean()
        means["hv_rank"] = means["hv"].rank(ascending=False, method="average")
        means["igd_rank"] = means["igd_plus"].rank(ascending=True, method="average")
        means["dataset"] = metrics_path.parent.name
        frames.append(means)
    if not frames:
        raise RuntimeError(f"no run_metrics.csv files under {SUMMARY_ROOT}")
    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(SUMMARY_ROOT / "dataset_means_and_ranks.csv", index=False)
    average = combined.groupby("algorithm")[["hv_rank", "igd_rank"]].mean()
    average.to_csv(SUMMARY_ROOT / "average_ranks.csv")
    print(f"summarized {len(frames)} controlled networks")


if __name__ == "__main__":
    main()

