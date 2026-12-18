"""Budget envelope preservation for variable-cardinality MO-TIC."""
import numpy as np
from .momsa8 import MOMSA8
from .momsa7 import NoDeficitInit


def representatives(front, limit, n, budget):
    """Greedily reduce directed loss to this method's own search archive."""
    if len(front) <= limit:
        return list(front)
    f = np.array([c.fitness for c in front]) / [n, budget, 1.]
    # Rows are targets. Extra cost or lower reach/fairness incurs loss.
    loss = np.linalg.norm(np.maximum(f[:, None] - f[None, :], 0), axis=2)
    sizes = np.rint(-budget*f[:, 1]).astype(int)
    weights = 1 / np.bincount(sizes)[sizes]
    chosen = []
    for col in (0, 2, 1):
        idx = int(np.argmax(f[:, col]))
        if idx not in chosen and len(chosen) < limit:
            chosen.append(idx)
    best = loss[:, chosen].min(axis=1)
    while len(chosen) < limit:
        gain = (weights[:, None]*np.maximum(best[:, None]-loss, 0)).sum(axis=0)
        gain[chosen] = -np.inf
        idx = int(np.argmax(gain))
        chosen.append(idx)
        best = np.minimum(best, loss[:, idx])
    return [front[i] for i in chosen]


class MOMSA9(MOMSA8):
    """Measure same-budget progress against all cheaper sets, then adapt."""
    adaptive = True
    dual = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pending = None
        self.history = {'adj': [], 'ordinary': []}
        self.diagnostics.update(events=[])

    def _offspring(self, parent, leader, progress):
        self.pending = None
        if not self.group_aware or self.budget < 2:
            return NoDeficitInit._offspring(self, parent, leader, progress)
        def rate(label):
            recent = self.history[label][-32:]
            return (2 + sum(recent))/(4 + len(recent))
        prob = rate('adj') / (rate('adj') + 2*rate('ordinary')) if self.adaptive else 1/3
        prob = float(np.clip(prob, .12, .5))
        genes = None
        mode = 'ordinary'
        if self.rng.random() < prob:
            width = self.budget - 1
            pos = self.cursor % (2*width)
            # Alternate focus on successive visits to each directed transition.
            reach = self.dual and (self.cursor//(2*width) + pos) % 2 == 1
            self.cursor += 1
            step = 1 if pos < width else -1
            k = pos+1 if step == 1 else 2*width-pos+1
            layer = (c for c in self.cache.values() if -c.fitness[1] == k)
            a,b = (0,2) if reach else (2,0)
            guide = max(layer, key=lambda c:(c.fitness[a],c.fitness[b]), default=None)
            if guide is not None:
                genes = self._adjacent(guide,step)
            if genes is not None:
                op = 'grow' if step == 1 else 'shrink'
                self.diagnostics[op] += 1
                mode = op + ('_reach' if reach else '_fair')
            else:
                self.diagnostics['fallback'] += 1
        if genes is None:
            genes = NoDeficitInit._offspring(self,parent,leader,progress)
        self.pending = (genes.tobytes(), mode, prob)
        return genes

    def evaluate(self, genes):
        pending, self.pending = self.pending, None
        key = genes.tobytes()
        if pending is None or pending[0] != key or key in self.cache:
            return super().evaluate(genes)
        k = int(genes.sum())
        prior = [c.fitness for c in self.cache.values() if -c.fitness[1] <= k]
        c = super().evaluate(genes)
        # A successful proposal is not weakly dominated by any earlier
        # solution with equal or lower cost. Never query validation data.
        if c.genes.tobytes() == key:
            success = not any(f[0] >= c.fitness[0] and f[2] >= c.fitness[2] for f in prior)
            _, mode, prob = pending
            self.history['ordinary' if mode == 'ordinary' else 'adj'].append(int(success))
            self.diagnostics['events'].append([len(self.cache),mode,k,prob,int(success)])
        return c


class Fixed(MOMSA9):
    adaptive = False


class FairOnly(MOMSA9):
    dual = False


METHODS = {'MO-MSA-v9': MOMSA9, 'Abl-v9-Fixed': Fixed, 'Abl-v9-FairOnly': FairOnly}
