from __future__ import annotations

from collections import deque

import numpy as np

from .data import TemporalNetwork, adjacency


class CascadeEvaluator:
    def __init__(self, network: TemporalNetwork, groups: np.ndarray, cascades: int, seed: int, horizon: float | None = None, common_random_numbers: bool = False):
        self.network = network
        self.groups = np.asarray(groups, dtype=object)
        self.cascades = int(cascades)
        self.rng = np.random.default_rng(seed)
        self.seed = int(seed)
        self.common_random_numbers = common_random_numbers
        self.outgoing = adjacency(network, horizon=horizon)
        self.group_names, self.group_index = np.unique(self.groups, return_inverse=True)
        self.group_sizes = np.bincount(self.group_index, minlength=len(self.group_names)).astype(float)
        self.fairness_available = len(self.group_names) >= 2

    def one(self, seeds: np.ndarray) -> tuple[int, float]:
        active_time = np.full(self.network.n, np.inf)
        queue: deque[int] = deque()
        for s in np.unique(seeds):
            active_time[int(s)] = float(self.network.time.min()) - 1.0
            queue.append(int(s))
        while queue:
            u = queue.popleft()
            tau = active_time[u]
            for v, t, p in self.outgoing[u]:
                if t <= tau or np.isfinite(active_time[v]):
                    continue
                if self.rng.random() < p:
                    active_time[v] = t
                    queue.append(v)
        active = np.isfinite(active_time)
        counts = np.bincount(self.group_index[active], minlength=len(self.group_names)).astype(float)
        rates = counts / np.maximum(self.group_sizes, 1.0)
        denom = len(rates) * np.sum(rates * rates)
        jain = float(np.sum(rates) ** 2 / denom) if denom > 0 and self.fairness_available else float("nan")
        return int(active.sum()), jain

    def evaluate(self, seeds: np.ndarray, cascades: int | None = None) -> tuple[float, float, float, float]:
        reps = self.cascades if cascades is None else int(cascades)
        if reps < 1:
            raise ValueError("cascades must be >= 1")
        if self.common_random_numbers:
            # Resetting gives each candidate the same cascade random stream.
            self.rng = np.random.default_rng(self.seed)
        values = np.asarray([self.one(seeds) for _ in range(reps)], dtype=float)
        spread = values[:, 0]
        fairness = values[:, 1]
        se = float(spread.std(ddof=1) / np.sqrt(reps)) if reps > 1 else 0.0
        return float(spread.mean()), float(fairness.mean()), se, float(fairness.std(ddof=1)) if reps > 1 else 0.0

