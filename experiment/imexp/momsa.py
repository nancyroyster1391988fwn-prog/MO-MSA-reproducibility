"""Final MO-MSA and component ablations used by the paper.

The public name is MO-MSA.  Earlier internal version labels are intentionally
absent from the experiment interface.
"""
from __future__ import annotations

import numpy as np
from copy import copy

from .algorithms import MOMSA2
from .momsa8 import MOMSA8
from .momsa9 import representatives


class MOMSA(MOMSA8):
    """MO-MSA with conditional cardinality-prefix expansion."""

    force_prefix = False
    prefix_quotas = (6, 4, 2)

    def initialize(self):
        population = super().initialize()
        self.prefix_enabled = bool(
            self.group_aware
            and any(
                candidate.fitness[1] == -1
                and candidate.fitness[0] >= 0.10 * self.n
                and candidate.fitness[2] >= 0.97
                for candidate in population
            )
        )
        self.prefix_enabled = self.prefix_enabled or self.force_prefix
        if not self.prefix_enabled:
            return population

        network = self.ev.network
        source, target = network.source, network.target
        degree = lambda values: np.bincount(values, minlength=self.n)
        miss = np.exp(
            np.bincount(
                target,
                weights=np.log1p(-network.probability),
                minlength=self.n,
            )
        )
        residual = miss + np.bincount(
            source,
            weights=network.probability * miss[target],
            minlength=self.n,
        )
        early = source[: max(1, len(source) // 10)]
        orders = [
            np.argsort(-score, kind="stable")
            for score in (degree(source) + degree(target), residual, degree(early))
        ]

        parent = np.zeros(self.n, dtype=np.uint8)
        for cardinality in range(1, self.budget + 1):
            proposals: list[int] = []
            for order, quota in zip(orders, self.prefix_quotas):
                for node in order:
                    if quota == 0:
                        break
                    if not parent[node] and node not in proposals:
                        proposals.append(int(node))
                        quota -= 1
            for node in proposals:
                genes = parent.copy()
                genes[node] = 1
                self.evaluate(genes)
            layer = (
                candidate
                for candidate in self.cache.values()
                if candidate.fitness[1] == -cardinality
            )
            parent = max(
                layer,
                key=lambda candidate: candidate.fitness[0] / self.n
                + 0.25 * candidate.fitness[2],
            ).genes
        return population


class NoPrefix(MOMSA8):
    """Remove conditional prefix expansion."""


class NoTemporalPrior(MOMSA):
    """Remove the temporal discount from initialization proposal scores."""

    def initialize(self):
        proxy = copy(self.ev)
        proxy.network = copy(self.ev.network)
        proxy.network.time = np.zeros_like(proxy.network.time)
        static = MOMSA8(
            proxy,
            self.pop_size,
            self.generations,
            self.budget,
            0,
            self.archive_size,
        )
        for field in (
            "temporal_rank",
            "temporal_order",
            "temporal_probability",
            "hybrid_score",
        ):
            setattr(self, field, getattr(static, field))
        return super().initialize()


class RandomFairExchange(MOMSA):
    """Replace coverage-guided equal-cardinality exchange by random exchange."""

    def _exchange(self, parent):
        selected = np.flatnonzero(parent.genes)
        available = self.pool[parent.genes[self.pool] == 0]
        if not len(selected) or not len(available):
            return None
        for flat in self.rng.permutation(len(selected) * len(available)):
            i, j = divmod(int(flat), len(available))
            genes = parent.genes.copy()
            genes[selected[i]], genes[available[j]] = 0, 1
            if genes.tobytes() not in self.cache:
                return genes
        return None


class NoAdjacent(MOMSA):
    """Remove adjacent-cardinality continuation while retaining prefix expansion."""

    def _offspring(self, parent, leader, progress):
        return MOMSA2._offspring(self, parent, leader, progress)


class AlwaysPrefix(MOMSA):
    """Always enable prefix expansion, used only in the mechanism supplement."""

    force_prefix = True


class NoResidualPrefix(MOMSA):
    """Move residual-coverage proposal slots to activity ranking."""

    prefix_quotas = (10, 0, 2)


__all__ = [
    "MOMSA",
    "NoPrefix",
    "NoTemporalPrior",
    "RandomFairExchange",
    "NoAdjacent",
    "AlwaysPrefix",
    "NoResidualPrefix",
    "representatives",
]
