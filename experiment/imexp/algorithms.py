from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

from .diffusion import CascadeEvaluator
from .metrics import pareto_indices


@dataclass
class Candidate:
    genes: np.ndarray
    fitness: np.ndarray  # maximize spread, minimize size, maximize fairness


def crowding_distance(f: np.ndarray) -> np.ndarray:
    n, m = f.shape
    distance = np.zeros(n)
    if n <= 2:
        return np.full(n, np.inf)
    for j in range(m):
        order = np.argsort(f[:, j])
        distance[order[[0, -1]]] = np.inf
        span = f[order[-1], j] - f[order[0], j]
        if span > 0:
            for k in range(1, n - 1):
                distance[order[k]] += (f[order[k + 1], j] - f[order[k - 1], j]) / span
    return distance


def trim_archive(candidates: list[Candidate], limit: int) -> list[Candidate]:
    unique: dict[bytes, Candidate] = {c.genes.tobytes(): c for c in candidates}
    items = list(unique.values())
    if not items:
        return []
    f = np.vstack([c.fitness for c in items])
    idx = np.flatnonzero(pareto_indices(f))
    front = [items[i] for i in idx]
    if len(front) > limit:
        distances = crowding_distance(np.vstack([c.fitness for c in front]))
        front = [front[i] for i in np.argsort(distances)[-limit:]]
    return front


def nondominated_fronts(f: np.ndarray) -> list[list[int]]:
    n = len(f)
    dominates = [[] for _ in range(n)]
    dominated_by = np.zeros(n, dtype=int)
    fronts: list[list[int]] = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if np.all(f[p] >= f[q]) and np.any(f[p] > f[q]):
                dominates[p].append(q)
            elif np.all(f[q] >= f[p]) and np.any(f[q] > f[p]):
                dominated_by[p] += 1
        if dominated_by[p] == 0:
            fronts[0].append(p)
    i = 0
    while i < len(fronts) and fronts[i]:
        following: list[int] = []
        for p in fronts[i]:
            for q in dominates[p]:
                dominated_by[q] -= 1
                if dominated_by[q] == 0:
                    following.append(q)
        if following:
            fronts.append(following)
        i += 1
    return fronts


def environmental_selection(candidates: list[Candidate], limit: int) -> list[Candidate]:
    unique: dict[bytes, Candidate] = {c.genes.tobytes(): c for c in candidates}
    items = list(unique.values())
    if len(items) <= limit:
        return items
    fitness = np.vstack([c.fitness for c in items])
    chosen: list[int] = []
    for front in nondominated_fronts(fitness):
        if len(chosen) + len(front) <= limit:
            chosen.extend(front)
            continue
        distance = crowding_distance(fitness[front])
        order = np.argsort(distance)[::-1]
        chosen.extend([front[i] for i in order[: limit - len(chosen)]])
        break
    return [items[i] for i in chosen]


class Optimizer:
    def __init__(self, evaluator: CascadeEvaluator, population: int, generations: int, budget: int, seed: int, archive_size: int = 100):
        self.ev, self.pop_size, self.generations, self.budget = evaluator, population, generations, budget
        self.rng = np.random.default_rng(seed)
        self.py_rng = random.Random(seed)
        self.archive_size = archive_size
        self.n = evaluator.network.n
        self.cache: dict[bytes, Candidate] = {}
        self.proposal_count = 0

    def repair(self, genes: np.ndarray) -> np.ndarray:
        genes = np.asarray(genes, dtype=np.uint8).copy()
        selected = np.flatnonzero(genes)
        if len(selected) > self.budget:
            drop = self.rng.choice(selected, len(selected) - self.budget, replace=False)
            genes[drop] = 0
        if not genes.any():
            genes[int(self.rng.integers(self.n))] = 1
        return genes

    def evaluate(self, genes: np.ndarray) -> Candidate:
        self.proposal_count += 1
        genes = self.repair(genes)
        key = genes.tobytes()
        if key not in self.cache:
            spread, fair, _, _ = self.ev.evaluate(np.flatnonzero(genes))
            objectives = [spread, -int(genes.sum())]
            if self.ev.fairness_available:
                objectives.append(fair)
            self.cache[key] = Candidate(genes.copy(), np.asarray(objectives, dtype=float))
        return self.cache[key]

    def initialize(self) -> list[Candidate]:
        pop = []
        for _ in range(self.pop_size):
            k = int(self.rng.integers(1, self.budget + 1))
            genes = np.zeros(self.n, dtype=np.uint8)
            genes[self.rng.choice(self.n, k, replace=False)] = 1
            pop.append(self.evaluate(genes))
        return pop

    def evolve(self, population: list[Candidate]) -> list[Candidate]:
        raise NotImplementedError

    def run(self) -> list[Candidate]:
        population = self.initialize()
        self.archive = trim_archive(population, self.archive_size)
        for _ in range(self.generations):
            offspring = self.evolve(population)
            population = environmental_selection(population + offspring, self.pop_size)
            self.archive = trim_archive(self.archive + population, self.archive_size)
            # Keep a fixed-size breeding population, including dominated points when needed.
            if len(population) < self.pop_size:
                extras = [c for c in offspring if all(c is not x for x in population)]
                population += extras[: self.pop_size - len(population)]
        return self.archive


class NSGA2(Optimizer):
    def evolve(self, population: list[Candidate]) -> list[Candidate]:
        children: list[Candidate] = []
        fitness = np.vstack([c.fitness for c in population])
        ranks = np.zeros(len(population), dtype=int)
        distances = np.zeros(len(population))
        for rank, front in enumerate(nondominated_fronts(fitness)):
            ranks[front] = rank
            distances[front] = crowding_distance(fitness[front])

        def tournament() -> Candidate:
            a, b = self.rng.integers(len(population), size=2)
            if ranks[a] != ranks[b]:
                return population[a if ranks[a] < ranks[b] else b]
            return population[a if distances[a] >= distances[b] else b]

        while len(children) < self.pop_size:
            a, b = tournament(), tournament()
            child = a.genes.copy()
            mask = self.rng.random(self.n) < 0.5
            child[mask] = b.genes[mask]
            mutate = self.rng.random(self.n) < (1.0 / self.n)
            child[mutate] ^= 1
            children.append(self.evaluate(child))
        return children


class MOMSA(Optimizer):
    """Archive-guided binary multi-objective search.

    The operator is intentionally explicit and reproducible: binary tournament
    parent selection, uniform crossover, adaptive bit mutation, and deterministic
    repair to the seed budget. The external archive supplies the second parent.
    """
    def evolve(self, population: list[Candidate]) -> list[Candidate]:
        children: list[Candidate] = []
        leaders = trim_archive(population, self.archive_size) or population
        progress = min(1.0, len(self.cache) / max(1, self.pop_size * self.generations))
        p_mut = (1.0 - progress) * min(0.15, 4.0 / self.n) + 1.0 / self.n
        while len(children) < self.pop_size:
            a, b = population[self.rng.integers(len(population))], leaders[self.rng.integers(len(leaders))]
            child = np.where(self.rng.random(self.n) < 0.5, a.genes, b.genes).astype(np.uint8)
            child[self.rng.random(self.n) < p_mut] ^= 1
            child = self.repair(child)
            children.append(self.evaluate(child))
        return children


class MOMSA2(Optimizer):
    """Temporal-topology-guided archive search for seed-set Pareto optimization.

    Unlike bit-wise crossover, this operator works directly on seed sets. It
    preserves useful common seeds, samples cardinalities across the Pareto range,
    and uses add/drop/swap neighborhoods guided by early weighted out-activity.
    """

    def __init__(self, evaluator: CascadeEvaluator, population: int, generations: int,
                 budget: int, seed: int, archive_size: int = 100):
        super().__init__(evaluator, population, generations, budget, seed, archive_size)
        net = evaluator.network
        if net.m:
            span = max(float(net.time.max() - net.time.min()), 1.0)
            recency = 1.0 - (net.time - net.time.min()) / span
            weights = np.maximum(net.probability, 1e-6) * (0.25 + 0.75 * recency)
            self.node_score = np.bincount(net.source, weights=weights, minlength=self.n).astype(float)
        else:
            self.node_score = np.ones(self.n, dtype=float)
        self.node_score += 1e-9
        self.node_probability = self.node_score / self.node_score.sum()

    def initialize(self) -> list[Candidate]:
        population: list[Candidate] = []
        for i in range(self.pop_size):
            k = 1 + (i % self.budget)
            genes = np.zeros(self.n, dtype=np.uint8)
            if i < self.pop_size // 2:
                chosen = self.rng.choice(self.n, k, replace=False, p=self.node_probability)
            else:
                chosen = self.rng.choice(self.n, k, replace=False)
            genes[chosen] = 1
            population.append(self.evaluate(genes))
        return population

    def _leader(self, leaders: list[Candidate]) -> Candidate:
        if len(leaders) <= 2:
            return leaders[int(self.rng.integers(len(leaders)))]
        distances = crowding_distance(np.vstack([c.fitness for c in leaders]))
        finite_values = distances[np.isfinite(distances)]
        boundary = float(finite_values.max() + 1.0) if len(finite_values) else 1.0
        finite = np.where(np.isfinite(distances), distances, boundary)
        weights = finite - finite.min() + 1e-6
        return leaders[int(self.rng.choice(len(leaders), p=weights / weights.sum()))]

    def _offspring(self, parent: Candidate, leader: Candidate, progress: float) -> np.ndarray:
        a, b = set(np.flatnonzero(parent.genes)), set(np.flatnonzero(leader.genes))
        common, pool = a & b, list(a | b)
        low, high = min(len(a), len(b)), max(len(a), len(b))
        target = int(self.rng.integers(max(1, low), min(self.budget, high) + 1))
        child = set(common)
        remaining = [x for x in pool if x not in child]
        self.rng.shuffle(remaining)
        child.update(remaining[: max(0, target - len(child))])
        while len(child) < target:
            candidate = int(self.rng.choice(self.n, p=self.node_probability))
            child.add(candidate)

        # Exploration starts with add/drop; exploitation increasingly uses guided swaps.
        move = self.rng.random()
        if move < 0.20 * (1.0 - progress) and len(child) < self.budget:
            child.add(int(self.rng.choice(self.n, p=self.node_probability)))
        elif move < 0.40 * (1.0 - progress) and len(child) > 1:
            child.remove(int(self.rng.choice(list(child))))
        else:
            selected = np.asarray(list(child), dtype=int)
            if len(selected):
                inverse = 1.0 / self.node_score[selected]
                remove = int(self.rng.choice(selected, p=inverse / inverse.sum()))
                child.remove(remove)
            for _ in range(16):
                add = int(self.rng.choice(self.n, p=self.node_probability))
                if add not in child:
                    child.add(add)
                    break
        genes = np.zeros(self.n, dtype=np.uint8)
        genes[list(child)] = 1
        return self.repair(genes)

    def evolve(self, population: list[Candidate]) -> list[Candidate]:
        leaders = trim_archive(population, self.archive_size) or population
        progress = min(1.0, len(self.cache) / max(1, self.pop_size * (self.generations + 1)))
        children: list[Candidate] = []
        local_keys: set[bytes] = set()
        while len(children) < self.pop_size:
            parent = population[int(self.rng.integers(len(population)))]
            leader = self._leader(leaders)
            genes = self._offspring(parent, leader, progress)
            # Try several neighborhoods before accepting a cached duplicate.
            for _ in range(8):
                key = genes.tobytes()
                if key not in self.cache and key not in local_keys:
                    break
                genes = self._offspring(parent, leader, progress)
            local_keys.add(genes.tobytes())
            children.append(self.evaluate(genes))
        return children


class MOMSA3(MOMSA2):
    """Persistent-archive, objective-sparse and group-aware MO-MSA.

    V3 keeps V2's temporal topology prior but does not let it monopolize the
    search. Leaders come from the persistent external archive, with preference
    for sparsely occupied objective-space cells. When group objectives exist,
    initialization and a bounded repair operator create solutions that cover
    missing groups. The operator is generic: it uses evaluator group labels and
    contains no dataset-specific nodes or thresholds.
    """

    def __init__(self, evaluator: CascadeEvaluator, population: int, generations: int,
                 budget: int, seed: int, archive_size: int = 100):
        super().__init__(evaluator, population, generations, budget, seed, archive_size)
        if hasattr(evaluator.group_index, "detach"):
            raw_groups = evaluator.group_index.detach().cpu().numpy().astype(int)
        else:
            raw_groups = np.asarray(evaluator.group_index, dtype=int)
        self.node_group = raw_groups
        self.group_count = int(raw_groups.max()) + 1 if len(raw_groups) else 0
        self.group_nodes = [np.flatnonzero(raw_groups == group) for group in range(self.group_count)]
        self.group_aware = bool(evaluator.fairness_available and self.group_count >= 2)
        self.repair_enabled = True
        self.repair_probability = 0.35

    def _sample_topology_node(self, allowed: np.ndarray | None = None) -> int:
        if allowed is None:
            return int(self.rng.choice(self.n, p=self.node_probability))
        weights = self.node_score[allowed]
        return int(self.rng.choice(allowed, p=weights / weights.sum()))

    def _ensure_group_coverage(self, genes: np.ndarray) -> np.ndarray:
        """Add one node from a missing group while preserving seed cardinality."""
        if not self.group_aware:
            return genes
        genes = genes.copy()
        selected = np.flatnonzero(genes)
        present = np.bincount(self.node_group[selected], minlength=self.group_count)
        missing = np.flatnonzero(present == 0)
        if not len(missing):
            return genes
        target_group = int(self.rng.choice(missing))
        add = self._sample_topology_node(self.group_nodes[target_group])
        if len(selected) >= self.budget:
            removable_groups = np.flatnonzero(present > 1)
            pool = selected[np.isin(self.node_group[selected], removable_groups)]
            if not len(pool):
                pool = selected
            inverse = 1.0 / self.node_score[pool]
            genes[int(self.rng.choice(pool, p=inverse / inverse.sum()))] = 0
        genes[add] = 1
        return self.repair(genes)

    def initialize(self) -> list[Candidate]:
        population: list[Candidate] = []
        for i in range(self.pop_size):
            # Stratification spans the full admissible cardinality range even
            # when population and budget differ.
            k = 1 + int(np.floor(i * self.budget / self.pop_size))
            k = min(k, self.budget)
            genes = np.zeros(self.n, dtype=np.uint8)
            if self.group_aware and i % 3 == 0:
                # Cycle the first seed through groups; for k >= group_count,
                # cover every group once before topology-guided completion.
                groups = list(range(self.group_count))
                self.rng.shuffle(groups)
                if k < self.group_count:
                    groups = [i % self.group_count]
                for group in groups[:k]:
                    genes[self._sample_topology_node(self.group_nodes[group])] = 1
            while int(genes.sum()) < k:
                if i < (2 * self.pop_size) // 3:
                    genes[self._sample_topology_node()] = 1
                else:
                    genes[int(self.rng.integers(self.n))] = 1
            population.append(self.evaluate(genes))
        return population

    def _leader(self, leaders: list[Candidate]) -> Candidate:
        if len(leaders) <= 2:
            return leaders[int(self.rng.integers(len(leaders)))]
        fitness = np.vstack([c.fitness for c in leaders])
        span = np.ptp(fitness, axis=0)
        normalized = (fitness - fitness.min(axis=0)) / np.where(span > 0, span, 1.0)
        cells = np.floor(np.clip(normalized, 0, 1) * 4.999999).astype(int)
        keys = [tuple(row) for row in cells]
        density = {key: keys.count(key) for key in set(keys)}
        sparse_weight = np.asarray([1.0 / density[key] for key in keys])
        distance = crowding_distance(fitness)
        finite = distance[np.isfinite(distance)]
        boundary = float(finite.max() + 1.0) if len(finite) else 1.0
        diversity = np.where(np.isfinite(distance), distance, boundary)
        if diversity.max() > diversity.min():
            diversity = (diversity - diversity.min()) / (diversity.max() - diversity.min())
        else:
            diversity = np.zeros_like(diversity)
        weights = sparse_weight * (1.0 + diversity)
        return leaders[int(self.rng.choice(len(leaders), p=weights / weights.sum()))]

    def evolve(self, population: list[Candidate]) -> list[Candidate]:
        leaders = getattr(self, "archive", None) or trim_archive(population, self.archive_size) or population
        progress = min(1.0, len(self.cache) / max(1, self.pop_size * (self.generations + 1)))
        children: list[Candidate] = []
        local_keys: set[bytes] = set()
        while len(children) < self.pop_size:
            parent = population[int(self.rng.integers(len(population)))]
            leader = self._leader(leaders)
            genes = self._offspring(parent, leader, progress)
            # Reserve part of the neighborhood budget for group coverage, but
            # retain ordinary topology moves so two-objective behavior remains.
            if self.group_aware and self.repair_enabled and self.rng.random() < self.repair_probability:
                genes = self._ensure_group_coverage(genes)
            for _ in range(8):
                key = genes.tobytes()
                if key not in self.cache and key not in local_keys:
                    break
                genes = self._offspring(parent, leader, progress)
                if self.group_aware and self.repair_enabled and self.rng.random() < self.repair_probability:
                    genes = self._ensure_group_coverage(genes)
            local_keys.add(genes.tobytes())
            children.append(self.evaluate(genes))
        return children


class MOMSA3NoTemporalPrior(MOMSA3):
    """Ablation: remove temporal-topology node weighting."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.node_score = np.ones(self.n, dtype=float)
        self.node_probability = np.full(self.n, 1.0 / self.n)


class MOMSA3NoGroupInit(MOMSA3):
    """Ablation: retain group repair but remove group-stratified initialization."""
    def initialize(self) -> list[Candidate]:
        return MOMSA2.initialize(self)


class MOMSA3NoGroupRepair(MOMSA3):
    """Ablation: retain group-aware initialization but disable repair."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.repair_enabled = False


class MOMSA3NoSparseLeader(MOMSA3):
    """Ablation: replace sparse objective-cell leader selection with crowding only."""
    def _leader(self, leaders: list[Candidate]) -> Candidate:
        return MOMSA2._leader(self, leaders)


class MOMSA3NoPersistentArchive(MOMSA3):
    """Ablation: leaders come from the current population only."""
    def evolve(self, population: list[Candidate]) -> list[Candidate]:
        saved = getattr(self, "archive", None)
        self.archive = None
        try:
            return super().evolve(population)
        finally:
            self.archive = saved


class MOMSA4(MOMSA3):
    """MO-MSA with imbalance-aware group repair.

    Repair is softened as the smallest group becomes tiny relative to the
    largest group. Missing groups are sampled proportional to the square root
    of their size, retaining diversity without letting a two-node group
    dominate the search.
    """

    def __init__(self, evaluator: CascadeEvaluator, population: int, generations: int,
                 budget: int, seed: int, archive_size: int = 100):
        super().__init__(evaluator, population, generations, budget, seed, archive_size)
        sizes = np.asarray([len(nodes) for nodes in self.group_nodes], dtype=float)
        positive = sizes[sizes > 0]
        balance = float(positive.min() / positive.max()) if len(positive) else 1.0
        # Below a 5% smallest/largest ratio, continuously transition from V3's
        # uniform, 0.35 repair to a softer size-aware repair. Above that point
        # V4 is deliberately identical to V3.
        severity = float(np.clip((0.05 - balance) / 0.05, 0.0, 1.0))
        self.repair_probability = 0.35 - 0.15 * severity
        self.group_sampling_weight = np.maximum(sizes, 1.0) ** (0.5 * severity)

    def _ensure_group_coverage(self, genes: np.ndarray) -> np.ndarray:
        if not self.group_aware:
            return genes
        genes = genes.copy()
        selected = np.flatnonzero(genes)
        present = np.bincount(self.node_group[selected], minlength=self.group_count)
        missing = np.flatnonzero(present == 0)
        if not len(missing):
            return genes
        weights = self.group_sampling_weight[missing]
        target_group = int(self.rng.choice(missing, p=weights / weights.sum()))
        add = self._sample_topology_node(self.group_nodes[target_group])
        if len(selected) >= self.budget:
            removable_groups = np.flatnonzero(present > 1)
            pool = selected[np.isin(self.node_group[selected], removable_groups)]
            if not len(pool):
                pool = selected
            inverse = 1.0 / self.node_score[pool]
            genes[int(self.rng.choice(pool, p=inverse / inverse.sum()))] = 0
        genes[add] = 1
        return self.repair(genes)


class RandomSearch(Optimizer):
    def evolve(self, population: list[Candidate]) -> list[Candidate]:
        return self.initialize()


class DegreeHeuristic:
    def __init__(self, evaluator: CascadeEvaluator, budget: int):
        self.ev, self.budget = evaluator, budget
        self.proposal_count = 0
        self.cache: dict[bytes, Candidate] = {}

    def run(self) -> list[Candidate]:
        scores = np.bincount(self.ev.network.source, minlength=self.ev.network.n)
        genes = np.zeros(self.ev.network.n, dtype=np.uint8)
        genes[np.argsort(scores)[-self.budget:]] = 1
        self.proposal_count = 1
        spread, fair, _, _ = self.ev.evaluate(np.flatnonzero(genes))
        objectives = [spread, -int(genes.sum())]
        if self.ev.fairness_available:
            objectives.append(fair)
        candidate = Candidate(genes, np.asarray(objectives, dtype=float))
        self.cache[genes.tobytes()] = candidate
        return [candidate]

