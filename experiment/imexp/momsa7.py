"""Budget-matched temporal search. Proxies only propose sets, never score them."""
import numpy as np

from .algorithms import MOMSA6NoCoverageSwap, trim_archive


class MOMSA7(MOMSA6NoCoverageSwap):
    deficit_init = True
    marginal_swap = True
    sparse_cost = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.diagnostics = dict(attempts=0, accepted=0, rejected=0, cached=0)
        if not self.group_aware:
            return
        net = self.ev.network
        keep = (net.rating >= 0) & (net.source != net.target)
        src, dst = net.source[keep], net.target[keep]
        t = net.time[keep].astype(float)
        w = net.probability[keep].astype(float)
        if len(t):
            w *= 1 - .75 * (t - t.min()) / max(np.ptp(t), 1.)
        # Expected direct service with independent retries, discounted for
        # late events. Count each destination at most once per source.
        edges, inv = np.unique(src.astype(np.int64)*self.n + dst, return_inverse=True)
        miss = np.ones(len(edges))
        np.multiply.at(miss, inv, 1 - np.clip(w, 0, 1))
        self.service = np.zeros((self.n, self.group_count))
        self.service[np.arange(self.n), self.node_group] = 1
        np.add.at(self.service, (edges//self.n, self.node_group[edges%self.n]), 1-miss)
        self.sizes = np.maximum(self.group_sizes, 1.)
        self.mass = self.service.sum(axis=1)
        self.pool = np.unique(np.concatenate([
            np.argsort(-column, kind='stable')[:max(16, self.budget)]
            for column in self.service.T] + [self.temporal_order[:2*self.budget]]))

    @staticmethod
    def _jain(rates):
        return rates.sum(axis=-1)**2 / np.maximum(
            rates.shape[-1]*(rates**2).sum(axis=-1), 1e-15)

    def _balanced_nodes(self, k):
        if not self.deficit_init:
            return super()._balanced_nodes(k)
        pool = self.pool
        counts = np.zeros(self.group_count)
        chosen = []
        for _ in range(k):
            rates = np.minimum((counts + self.service[pool])/self.sizes, 1.)
            score = self._jain(rates) + .25*self.mass[pool]/self.mass[pool].max()
            node = int(pool[np.argmax(score)])
            counts += self.service[node]
            chosen.append(node)
            pool = pool[pool != node]
        return np.asarray(chosen)

    def _exchange(self, parent):
        # Use the measured coverage of this exact set, never an unevaluated
        # crossover child's coverage inferred from a different-sized guide.
        rates = self.coverage_cache[parent.genes.tobytes()]
        selected = np.flatnonzero(parent.genes)
        pool = self.pool[parent.genes[self.pool] == 0]
        if not len(pool) or not np.isfinite(rates).all():
            return None
        delta = self.service[pool][None,:,:] - self.service[selected][:,None,:]
        predicted = np.clip(rates + delta/self.sizes, 0., 1.)
        gain = self._jain(predicted) - self._jain(rates)
        spread = delta.sum(axis=-1)/max(parent.fitness[0], 1.)
        valid = (gain > 1e-6) & (spread >= -.03) & (predicted.min(axis=-1) >= rates.min()-1e-12)
        utility = gain + .25*spread
        for flat in np.argsort(-np.where(valid, utility, -np.inf), axis=None, kind='stable'):
            i, j = np.unravel_index(flat, valid.shape)
            if not valid[i,j]:
                break
            genes = parent.genes.copy()
            genes[selected[i]], genes[pool[j]] = 0, 1
            if genes.tobytes() not in self.cache:
                return genes
            self.diagnostics['cached'] += 1
        return None

    def evolve(self, population):
        leaders = getattr(self, 'archive', None) or trim_archive(population, self.archive_size)
        sizes = np.array([int(c.genes.sum()) for c in leaders])
        weights = 1. / np.bincount(sizes)[sizes] if self.sparse_cost else np.ones(len(sizes))
        children = []
        progress = min(1., len(self.cache)/max(1, getattr(self, 'unique_limit',
                                                        self.pop_size*(self.generations+1))))
        for i in range(self.pop_size):
            genes = None
            if self.group_aware and self.marginal_swap and i % 4 == 3:
                self.diagnostics['attempts'] += 1
                parent = leaders[self.rng.choice(len(leaders), p=weights/weights.sum())]
                genes = self._exchange(parent)
                self.diagnostics['accepted' if genes is not None else 'rejected'] += 1
            if genes is None:
                parent = population[self.rng.integers(len(population))]
                leader = self._leader(leaders)
                for _ in range(13):
                    genes = self._offspring(parent, leader, progress)
                    if genes.tobytes() not in self.cache:
                        break
            children.append(self.evaluate(genes))
        return children


class NoDeficitInit(MOMSA7):
    deficit_init = False


class NoMarginalSwap(MOMSA7):
    marginal_swap = False


class NoSparseCost(MOMSA7):
    sparse_cost = False


METHODS = {'MO-MSA-v7': MOMSA7, 'Abl-v7-NoDeficitInit': NoDeficitInit,
           'Abl-v7-NoMarginalSwap': NoMarginalSwap, 'Abl-v7-NoSparseCost': NoSparseCost}
