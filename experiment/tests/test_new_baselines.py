import numpy as np
import pytest
from imexp.data import TemporalNetwork
from imexp.algorithms import MOMSA3, MOMSA4, NSGA2
from imexp.pymoo_baselines import MOEADBinary, SPEA2Binary, NSGA3Binary, reference_directions
from imexp.domain_baselines import CEAFIMMultiobjective, SetMOGWOMultiobjective
from imexp.baseline_protocol import run_unique_budget
from imexp.metrics import pareto_indices


class ToyEvaluator:
    def __init__(self):
        n=12
        self.network=TemporalNetwork([str(i) for i in range(n)],np.arange(n),np.roll(np.arange(n),-1),np.arange(n,dtype=float),np.full(n,.1),np.zeros(n),'toy')
        self.group_index=np.arange(n)%3
        self.fairness_available=True
        self.calls=0
    def evaluate(self,seeds):
        self.calls+=1
        counts=np.bincount(self.group_index[seeds],minlength=3)
        spread=float(np.sum(1+np.asarray(seeds)/12))
        fair=float(counts.sum()**2/(3*np.square(counts).sum()))
        return spread,fair,0.,0.


CLASSES=[MOEADBinary,SPEA2Binary,NSGA3Binary,CEAFIMMultiobjective,SetMOGWOMultiobjective,MOMSA3,MOMSA4,NSGA2]


@pytest.mark.parametrize('cls',CLASSES)
def test_unique_budget_feasible_reproducible_nondominated(cls):
    snapshots=[]
    for _ in range(2):
        ev=ToyEvaluator()
        opt=cls(ev,6,4,4,123,30)
        front=run_unique_budget(opt,30)
        assert ev.calls==len(opt.cache)<=30
        if cls is SetMOGWOMultiobjective:
            assert opt.budget_status in ['complete','stalled_proposal_cap']
        else:
            assert ev.calls==30 and opt.budget_status=='complete'
        assert opt.proposal_count>=30
        assert all(1<=c.genes.sum()<=4 for c in opt.cache.values())
        assert pareto_indices(np.array([c.fitness for c in front])).all()
        snapshots.append([(c.genes.tobytes(),tuple(c.fitness)) for c in front])
    assert snapshots[0]==snapshots[1]


def test_reference_directions_and_incompatible_population():
    refs=reference_directions(3,21)
    assert refs.shape==(21,3)
    assert np.allclose(refs.sum(1),1)
    assert all(any(np.allclose(row,e) for row in refs) for e in np.eye(3))
    with pytest.raises(ValueError):
        reference_directions(3,20)


def test_set_operator_exploitation_and_exploration():
    opt=SetMOGWOMultiobjective(ToyEvaluator(),6,4,4,7,30)
    current={0,1,2,3}; leader={2,3,4,5}; available=set(range(12))
    x,pool=opt.update_set(current,leader,available,0.)
    assert x==leader and pool==available
    x,pool=opt.update_set(current,leader,available,1.5)
    assert len(x)==4 and len(x-leader)>len(current-leader)
    assert pool==available-(x-current)


def test_cea_urgency_and_initialization():
    opt=CEAFIMMultiobjective(ToyEvaluator(),6,4,4,7,30)
    before=opt.community_weights(set())
    after=opt.community_weights({0})
    assert np.all(after<=before) and np.any(after<before)
    pop=opt.initialize()
    assert [int(c.genes.sum()) for c in pop]==[1,1,2,3,3,4]
