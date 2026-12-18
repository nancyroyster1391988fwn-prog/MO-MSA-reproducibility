"""Adjacent-cardinality continuation for MO-MSA. Only TIC scores enter selection."""
import numpy as np

from .momsa7 import NoDeficitInit


class MOMSA8(NoDeficitInit):
    """Reuse the best measured fair set at k to propose a set at k +/- 1."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cursor = 0
        self.diagnostics.update(grow=0, shrink=0, fallback=0)

    def _adjacent(self, parent, step):
        rates = self.coverage_cache[parent.genes.tobytes()]
        if not np.isfinite(rates).all():
            return None
        if step == 1:
            nodes = self.pool[parent.genes[self.pool] == 0]
        else:
            nodes = np.flatnonzero(parent.genes)
        if not len(nodes):
            return None
        # The seed itself is certain. Discount outgoing service by the
        # fraction still uncovered in the respective destination group.
        change = self.service[nodes] * (1. - rates)
        change[np.arange(len(nodes)), self.node_group[nodes]] += rates[self.node_group[nodes]]
        predicted = np.clip(rates + step * change / self.sizes, 0., 1.)
        mass = predicted @ self.sizes
        utility = self._jain(predicted) + .25 * mass / max(parent.fitness[0], 1.)
        for i in np.argsort(-utility, kind='stable'):
            genes = parent.genes.copy()
            genes[nodes[i]] = int(step == 1)
            if genes.tobytes() not in self.cache:
                return genes
        return None

    def _offspring(self, parent, leader, progress):
        # Reserve one in three ordinary proposals. V7's exchange slots remain.
        if self.group_aware and self.budget > 1 and self.rng.random() < 1/3:
            width = self.budget - 1
            pos = self.cursor % (2 * width)
            self.cursor += 1
            step = 1 if pos < width else -1
            k = pos + 1 if step == 1 else 2 * width - pos + 1
            layer = (c for c in self.cache.values() if -c.fitness[1] == k)
            guide = max(layer, key=lambda c: (c.fitness[2], c.fitness[0]), default=None)
            if guide is not None:
                genes = self._adjacent(guide, step)
                if genes is not None:
                    self.diagnostics['grow' if step == 1 else 'shrink'] += 1
                    return genes
            self.diagnostics['fallback'] += 1
        return super()._offspring(parent, leader, progress)


METHODS = {'MO-MSA-v8': MOMSA8}
