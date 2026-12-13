"""pymoo 0.6.1.6 engines with explicit binary seed-set operators."""
import math
import numpy as np
from .algorithms import Optimizer, trim_archive


def reference_directions(n_obj, population):
    from pymoo.util.ref_dirs import get_reference_directions
    partitions = 1
    while math.comb(partitions+n_obj-1,n_obj-1) < population:
        partitions += 1
    refs = get_reference_directions('das-dennis',n_obj,n_partitions=partitions)
    if len(refs) != population:
        raise ValueError(f'Population {population} does not match a complete {n_obj}D simplex lattice; use {len(refs)}')
    return refs


class PymooBaseline(Optimizer):
    engine = ''

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.seed = int(kwargs.get('seed',args[4] if len(args)>4 else 0))

    def run(self):
        import pymoo
        if pymoo.__version__ != '0.6.1.6':
            raise RuntimeError('Baseline protocol requires pymoo==0.6.1.6')
        from pymoo.core.problem import Problem
        from pymoo.core.sampling import Sampling
        from pymoo.core.repair import Repair
        from pymoo.operators.crossover.ux import UniformCrossover
        from pymoo.operators.mutation.bitflip import BitflipMutation
        from pymoo.algorithms.moo.moead import MOEAD
        from pymoo.algorithms.moo.spea2 import SPEA2, SPEA2Survival
        from pymoo.algorithms.moo.nsga3 import NSGA3
        from pymoo.decomposition.tchebicheff import Tchebicheff
        from pymoo.optimize import minimize
        owner=self
        m=3 if self.ev.fairness_available else 2

        class SeedProblem(Problem):
            def __init__(self):
                super().__init__(n_var=owner.n,n_obj=m,xl=0,xu=1,vtype=bool)
            def _evaluate(self,X,out,*args,**kwargs):
                # Natural fixed scales: spread/n, seed_count/budget, Jain/1.
                scale=np.array([owner.n,owner.budget]+([1.] if m==3 else []))
                out['F']=np.array([-owner.evaluate(x.astype(np.uint8)).fitness/scale for x in X])

        class SeedSampling(Sampling):
            def _do(self,problem,n_samples,random_state=None,**kwargs):
                X=np.zeros((n_samples,owner.n),dtype=bool)
                for x in X:
                    k=int(random_state.integers(1,owner.budget+1))
                    x[random_state.choice(owner.n,k,replace=False)]=True
                return X

        class SeedRepair(Repair):
            def _do(self,problem,X,**kwargs):
                return np.array([owner.repair(x).astype(bool) for x in X])

        common=dict(sampling=SeedSampling(),repair=SeedRepair(),
                    crossover=UniformCrossover(prob=1.),mutation=BitflipMutation(prob=1.,prob_var=1./self.n))
        if self.engine=='MOEA/D':
            algorithm=MOEAD(ref_dirs=reference_directions(m,self.pop_size),n_neighbors=min(10,self.pop_size),
                            decomposition=Tchebicheff(),prob_neighbor_mating=.9,**common)
        elif self.engine=='SPEA2':
            algorithm=SPEA2(pop_size=self.pop_size,survival=SPEA2Survival(),eliminate_duplicates=False,**common)
        else:
            algorithm=NSGA3(ref_dirs=reference_directions(m,self.pop_size),pop_size=self.pop_size,eliminate_duplicates=False,**common)
        maximum=getattr(self,'unique_limit',0)*50 or self.pop_size*(self.generations+1)
        minimize(SeedProblem(),algorithm,termination=('n_eval',maximum),
                 seed=self.seed,verbose=False,copy_algorithm=False)
        self.archive=trim_archive(list(self.cache.values()),self.archive_size)
        return self.archive


class MOEADBinary(PymooBaseline):
    engine='MOEA/D'


class SPEA2Binary(PymooBaseline):
    engine='SPEA2'


class NSGA3Binary(PymooBaseline):
    engine='NSGA-III'
