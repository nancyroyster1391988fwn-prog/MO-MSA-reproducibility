"""Explicit three-objective TIC adaptations; NOT original-paper reproductions.

CEA-FIM: Ma et al., doi:10.1109/TETC.2024.3403891, Algorithms 1--4.
SetMOGWO: Razaghi et al., On the Group-Fairness-Aware Influence
Maximization in Social Networks, Algorithm 1; upstream mroayaei/setMOGWO.
FIMMOGA++: Srinivas et al., doi:10.1109/BIGDATASERVICE70481.2026.00027,
Algorithms 2--4.
NAMSA: Bhakta et al., doi:10.1109/ACCESS.2026.3663417, Algorithms 1--2.
FIMM: Rui et al., doi:10.1109/TKDE.2025.3564283, Algorithms 1--2.
See BASELINES.md for all changes in objectives, cardinality and survival.
"""
import numpy as np
from .algorithms import Optimizer, environmental_selection, trim_archive


class CEAFIMMultiobjective(Optimizer):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        import networkx as nx
        net=self.ev.network
        g=nx.DiGraph()
        g.add_nodes_from(range(self.n))
        g.add_edges_from((int(u),int(v)) for u,v,p in zip(net.source,net.target,net.probability) if p>0)
        # Static unweighted projection is solely a search prior; evaluation is TIC.
        parts=nx.community.louvain_communities(g.to_undirected(),seed=0) if g.number_of_edges() else [{n} for n in g]
        self.communities=[np.array(sorted(c),dtype=int) for c in sorted(parts,key=lambda c:min(c))]
        self.node_community=np.zeros(self.n,dtype=int)
        for i,c in enumerate(self.communities):
            self.node_community[c]=i
        raw=self.ev.group_index
        self.groups=raw.cpu().numpy() if hasattr(raw,'cpu') else np.asarray(raw)
        self.group_sizes=np.bincount(self.groups)
        self.counts=np.array([np.bincount(self.groups[c],minlength=len(self.group_sizes)) for c in self.communities])
        pagerank=nx.pagerank(g,alpha=.85)
        self.pr=np.array([pagerank[n] for n in range(self.n)])

    def community_weights(self,selected):
        used=np.unique(self.node_community[list(selected)]) if selected else np.array([],dtype=int)
        covered=self.counts[used].sum(axis=0) if len(used) else np.zeros(len(self.group_sizes))
        urgency=np.exp(-covered/self.group_sizes)
        return np.array([len(c) for c in self.communities])*((self.counts>0)@urgency)

    def draw_node(self,selected,top=False):
        pools=[c[~np.isin(c,list(selected))] for c in self.communities]
        weights=self.community_weights(selected)
        weights[np.array([len(c)==0 for c in pools])]=0
        ci=int(self.rng.choice(len(pools),p=weights/weights.sum()))
        pool=pools[ci]
        if top:
            return int(pool[np.argmax(self.pr[pool])])
        probs=self.pr[pool]
        return int(self.rng.choice(pool,p=probs/probs.sum()))

    def initialize(self):
        pop=[]
        for i in range(self.pop_size):
            k=1+int(i*self.budget/self.pop_size)
            chosen=set()
            while len(chosen)<k:
                chosen.add(self.draw_node(chosen,top=True))
            genes=np.zeros(self.n,dtype=np.uint8)
            genes[list(chosen)]=1
            pop.append(self.evaluate(genes))
        return pop

    def evolve(self,population):
        # Replace the original MF-DCV ranking with Pareto rank/crowding order.
        from .algorithms import nondominated_fronts, crowding_distance
        order=[]
        f=np.array([c.fitness for c in population])
        for front in nondominated_fronts(f):
            order.extend(np.array(front)[np.argsort(-crowding_distance(f[front]),kind='stable')].tolist())
        parents=[list(np.flatnonzero(population[i].genes)) for i in order]
        children=[p.copy() for p in parents]
        for i in range(len(parents)//2):
            j=len(parents)-i-1
            for pos in range(min(len(parents[i]),len(parents[j]))):
                if self.rng.random()<.6:
                    children[i][pos],children[j][pos]=children[j][pos],children[i][pos]
        result=[]
        for i in range(self.pop_size):
            pi=i%len(parents)
            nodes=list(dict.fromkeys(children[pi]))
            target=len(parents[pi])
            while len(nodes)<target:
                nodes.append(self.draw_node(set(nodes)))
            for pos in range(len(nodes)):
                if self.rng.random()<.1:
                    nodes[pos]=self.draw_node(set(nodes[:pos]+nodes[pos+1:]))
            assert len(set(nodes))==target
            genes=np.zeros(self.n,dtype=np.uint8)
            genes[nodes]=1
            result.append(self.evaluate(genes))
        return result


class SetMOGWOMultiobjective(Optimizer):
    native_unique_budget_run=True

    def _sample(self,values,count):
        return set(self.rng.choice(sorted(values),count,replace=False).tolist()) if count else set()

    def update_set(self,current,leader,available,A):
        if abs(A)<1:
            old=current-leader
            new=leader-current
            step=min(int(np.ceil((1-abs(A))*len(old))),len(old),len(new))
            return (current-self._sample(old,step))|self._sample(new,step),available
        old=current&leader
        new=available-(current|leader)
        step=min(int(np.ceil((abs(A)-1)*len(current-leader))),len(old),len(new))
        added=self._sample(new,step)
        return (current-self._sample(old,step))|added,available-added

    def run(self):
        # Each wolf retains its own initial cardinality, spanning 1..budget.
        wolves=[]
        for i in range(self.pop_size):
            k=1+int(i*self.budget/self.pop_size)
            genes=np.zeros(self.n,dtype=np.uint8)
            genes[self.rng.choice(self.n,k,replace=False)]=1
            wolves.append(self.evaluate(genes))
        universe=set(range(self.n))
        pools=[universe.copy() for _ in wolves]
        self.archive=trim_archive(wolves,self.archive_size)
        steps=self.generations if not hasattr(self,'unique_limit') else self.unique_limit*50
        for generation in range(steps):
            limit=getattr(self,'unique_limit',self.pop_size*(self.generations+1))
            progress=min(1.,len(self.cache)/limit)
            a=2*(1-progress)
            leaders=[set(np.flatnonzero(self.archive[int(j)].genes)) for j in self.rng.choice(len(self.archive),3,replace=len(self.archive)<3)]
            new_wolves=[]
            for i,wolf in enumerate(wolves):
                current=set(np.flatnonzero(wolf.genes))
                if len(pools[i])<2*len(current):
                    pools[i]=universe.copy()
                distances=[len(current-l) for l in leaders]
                near=np.flatnonzero(distances==np.min(distances))
                leader=leaders[int(self.rng.choice(near))]
                # C/2 is a sampling fraction; round upward as in the paper.
                r1,r2=self.rng.random(2)
                leader=self._sample(leader,int(np.ceil(r2*len(leader))))
                chosen,pools[i]=self.update_set(current,leader,pools[i],2*a*r1-a)
                assert len(chosen)==len(current)
                genes=np.zeros(self.n,dtype=np.uint8)
                genes[list(chosen)]=1
                new_wolves.append(self.evaluate(genes))
            wolves=new_wolves
            self.archive=trim_archive(self.archive+wolves,self.archive_size)
        return self.archive


class FIMMOGAPlusMultiobjective(Optimizer):
    """Operator-level FIMMOGA++ adaptation to the common MO-TIC evaluator.

    The original method uses fixed-cardinality sets, RIS fitness, five
    objectives and NSGA-III.  This version retains mixed heuristic/random
    initialization, uniform set crossover, group-aware replacement and
    NSGA-III survival, while the common evaluator supplies spread/-size/Jain.
    """

    native_unique_budget_run=True

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        net=self.ev.network
        self.score=(np.bincount(net.source,minlength=self.n)+
                    np.bincount(net.target,minlength=self.n)).astype(float)+1e-9
        raw=self.ev.group_index
        self.groups=(raw.detach().cpu().numpy().astype(int)
                     if hasattr(raw,'detach') else np.asarray(raw,dtype=int))
        self.group_count=int(self.groups.max())+1 if len(self.groups) else 0
        self.group_nodes=[np.flatnonzero(self.groups==g) for g in range(self.group_count)]
        self.top_order=np.argsort(-self.score,kind='stable')

    def _cardinality(self,index):
        return min(self.budget,1+int(index*self.budget/self.pop_size))

    def _balanced_set(self,k):
        chosen=[]
        cursors=np.zeros(self.group_count,dtype=int)
        orders=[nodes[np.argsort(-self.score[nodes],kind='stable')]
                for nodes in self.group_nodes]
        while len(chosen)<k:
            progressed=False
            for g,nodes in enumerate(orders):
                if len(chosen)>=k:
                    break
                while cursors[g]<len(nodes) and int(nodes[cursors[g]]) in chosen:
                    cursors[g]+=1
                if cursors[g]<len(nodes):
                    chosen.append(int(nodes[cursors[g]])); cursors[g]+=1
                    progressed=True
            if not progressed:
                break
        return chosen

    def initialize(self):
        population=[]
        for i in range(self.pop_size):
            k=self._cardinality(i)
            if i%3==0:
                nodes=self.top_order[:k]
            elif i%3==1 and self.group_count>1:
                nodes=np.asarray(self._balanced_set(k),dtype=int)
            else:
                nodes=self.rng.choice(self.n,k,replace=False)
            genes=np.zeros(self.n,dtype=np.uint8); genes[nodes]=1
            population.append(self.evaluate(genes))
        return population

    def _mutate(self,genes):
        selected=np.flatnonzero(genes)
        if not len(selected):
            return self.repair(genes)
        counts=np.bincount(self.groups[selected],minlength=self.group_count)
        over=int(np.flatnonzero(counts==counts.max())[0])
        pool=selected[self.groups[selected]==over]
        remove=int(pool[np.argmin(self.score[pool])]) if len(pool) else int(selected[0])
        target=int(np.flatnonzero(counts==counts.min())[0])
        available=self.group_nodes[target]
        available=available[genes[available]==0]
        if not len(available):
            available=np.flatnonzero(genes==0)
        if len(available):
            # The original uses RR marginal gain. Static event activity is an
            # algorithm-independent search proxy; TIC remains the evaluator.
            shortlist=available[np.argpartition(self.score[available],
                -min(32,len(available)))[-min(32,len(available)):]]
            add=int(shortlist[self.rng.integers(len(shortlist))])
            genes=genes.copy(); genes[remove]=0; genes[add]=1
        return self.repair(genes)

    def evolve(self,population):
        children=[]
        while len(children)<self.pop_size:
            a,b=self.rng.choice(len(population),2,replace=True)
            sa=set(np.flatnonzero(population[int(a)].genes))
            sb=set(np.flatnonzero(population[int(b)].genes))
            target=len(sa) if self.rng.random()<.5 else len(sb)
            common=list(sa&sb); union=list(sa|sb)
            self.rng.shuffle(union)
            child=set(common[:target])
            child.update(x for x in union if x not in child and len(child)<target)
            while len(child)<target:
                child.add(int(self.rng.integers(self.n)))
            genes=np.zeros(self.n,dtype=np.uint8); genes[list(child)]=1
            if self.rng.random()<.8:
                genes=self._mutate(genes)
            children.append(self.evaluate(genes))
        return children

    def _survival(self,candidates):
        from pymoo.algorithms.moo.nsga3 import ReferenceDirectionSurvival
        from pymoo.core.population import Population
        from pymoo.core.problem import Problem
        from .pymoo_baselines import reference_directions
        unique={c.genes.tobytes():c for c in candidates}
        items=list(unique.values())
        if len(items)<=self.pop_size:
            return items
        m=len(items[0].fitness)
        refs=reference_directions(m,self.pop_size)
        scale=np.array([self.n,self.budget]+([1.] if m==3 else []))
        f=np.array([-c.fitness/scale for c in items])
        pop=Population.new('X',np.array([c.genes for c in items]),'F',f)
        problem=Problem(n_var=self.n,n_obj=m,xl=0,xu=1,vtype=bool)
        selected=ReferenceDirectionSurvival(refs).do(
            problem,pop,n_survive=self.pop_size,random_state=self.rng)
        lookup={c.genes.tobytes():c for c in items}
        return [lookup[np.asarray(x,dtype=np.uint8).tobytes()] for x in selected.get('X')]

    def run(self):
        population=self.initialize()
        self.archive=trim_archive(population,self.archive_size)
        while True:
            offspring=self.evolve(population)
            population=self._survival(population+offspring)
            self.archive=trim_archive(self.archive+population,self.archive_size)


class NAMSAMultiobjective(Optimizer):
    """Non-dominated archived simulated-annealing adaptation for MO-TIC."""

    native_unique_budget_run=True

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        net=self.ev.network
        self.score=(np.bincount(net.source,minlength=self.n)+
                    np.bincount(net.target,minlength=self.n)).astype(float)+1e-9
        keep=max(self.budget,min(self.n,int(np.ceil(.25*self.n))))
        self.node_pool=np.argpartition(self.score,-keep)[-keep:]

    def initialize(self):
        population=[]
        weights=self.score[self.node_pool]; weights=weights/weights.sum()
        for i in range(self.pop_size):
            k=min(self.budget,1+int(i*self.budget/self.pop_size))
            nodes=self.rng.choice(self.node_pool,k,replace=False,p=weights)
            genes=np.zeros(self.n,dtype=np.uint8); genes[nodes]=1
            population.append(self.evaluate(genes))
        return population

    @staticmethod
    def _dominates(a,b):
        return bool(np.all(a>=b) and np.any(a>b))

    def _neighbor(self,current,progress):
        genes=current.genes.copy(); selected=np.flatnonzero(genes)
        move=self.rng.random()
        if move<.20*(1-progress) and len(selected)<self.budget:
            candidates=self.node_pool[genes[self.node_pool]==0]
            if len(candidates): genes[int(self.rng.choice(candidates))]=1
        elif move<.40*(1-progress) and len(selected)>1:
            inverse=1/self.score[selected]
            genes[int(self.rng.choice(selected,p=inverse/inverse.sum()))]=0
        else:
            inverse=1/self.score[selected]
            genes[int(self.rng.choice(selected,p=inverse/inverse.sum()))]=0
            candidates=self.node_pool[genes[self.node_pool]==0]
            if len(candidates):
                weights=self.score[candidates]; weights=weights/weights.sum()
                genes[int(self.rng.choice(candidates,p=weights))]=1
        return self.repair(genes)

    def _acceptance(self,current,candidate,temperature):
        if self._dominates(candidate.fitness,current.fitness):
            return True
        if not self._dominates(current.fitness,candidate.fitness):
            return True
        values=np.array([c.fitness for c in self.cache.values()])
        ranges=np.ptp(values,axis=0); ranges[ranges==0]=1.
        dominators=[c for c in self.archive if self._dominates(c.fitness,candidate.fitness)]
        comparison=dominators+[current]
        amounts=[np.prod(np.abs(c.fitness-candidate.fitness)/ranges) for c in comparison]
        amount=float(np.mean(amounts)) if amounts else 0.
        exponent=min(700.,amount*temperature)
        return bool(self.rng.random()<1/(1+np.exp(exponent)))

    def run(self):
        population=self.initialize()
        self.archive=trim_archive(population,self.archive_size)
        current=self.archive[int(self.rng.integers(len(self.archive)))]
        while True:
            limit=getattr(self,'unique_limit',self.pop_size*(self.generations+1))
            progress=min(1.,len(self.cache)/max(1,limit))
            # Paper values Tmax=100, Tmin=1e-6 and gamma=.8 are mapped to
            # the common unique-evaluation budget by geometric interpolation.
            temperature=100.*((1e-6/100.)**progress)
            genes=self._neighbor(current,progress)
            candidate=self.evaluate(genes)
            if self._acceptance(current,candidate,temperature):
                current=candidate
            self.archive=trim_archive(self.archive+[candidate],self.archive_size)


class FIMMWelfareMultiobjective(Optimizer):
    """Budgeted welfare-greedy FIMM adaptation to temporal MO-TIC.

    The paper's scalable contribution is an unbiased RIS estimator for a
    fixed-k welfare objective. Temporal reverse sampling is outside the common
    evaluator, so this adaptation preserves welfare-greedy prefix construction
    but estimates every proposed prefix with the same TIC simulator used by all
    methods. The evaluated prefixes form the common three-objective archive.
    """

    native_unique_budget_run=True

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        net=self.ev.network
        self.score=(np.bincount(net.source,minlength=self.n)+
                    np.bincount(net.target,minlength=self.n)).astype(float)+1e-9
        raw=self.ev.group_index
        self.groups=(raw.detach().cpu().numpy().astype(int)
                     if hasattr(raw,'detach') else np.asarray(raw,dtype=int))
        self.group_count=int(self.groups.max())+1 if len(self.groups) else 0
        self.group_sizes=np.bincount(self.groups,minlength=self.group_count).astype(float)
        self.alpha=.5
        self.welfare_cache={}
        # Deterministic high-activity pool plus random exploration.  The pool
        # is only a proposal device; all objective values come from TIC.
        keep=max(self.budget,min(self.n,max(256,int(np.ceil(.01*self.n)))))
        self.node_pool=np.argpartition(self.score,-keep)[-keep:]

    def evaluate(self,genes):
        repaired=self.repair(genes)
        key=repaired.tobytes()
        unseen=key not in self.cache
        candidate=super().evaluate(repaired)
        if unseen:
            rates=getattr(self.ev,'last_group_mean_rates',None)
            if rates is None:
                # CPU/test fallback. Production CUDA evaluation exposes
                # group reach rates from the same cascades.
                counts=np.bincount(self.groups[np.flatnonzero(repaired)],
                                   minlength=self.group_count).astype(float)
                rates=counts/np.maximum(self.group_sizes,1.)
            rates=np.asarray(rates,dtype=float)
            self.welfare_cache[key]=float(np.sum(self.group_sizes*np.power(
                np.clip(rates,0.,None),self.alpha)))
        return candidate

    def initialize(self):
        # The native run constructs prefixes; this method supports common
        # integration tests and returns stratified one-step starting points.
        population=[]
        order=self.node_pool[np.argsort(-self.score[self.node_pool],kind='stable')]
        for i in range(self.pop_size):
            k=min(self.budget,1+int(i*self.budget/self.pop_size))
            start=(i*k)%len(order)
            nodes=np.resize(order,k+start)[start:start+k]
            genes=np.zeros(self.n,dtype=np.uint8); genes[nodes]=1
            population.append(self.evaluate(genes))
        return population

    def _new_proposals(self,selected,count):
        candidates=self.node_pool[~np.isin(self.node_pool,list(selected))]
        if not len(candidates):
            candidates=np.setdiff1d(np.arange(self.n),np.asarray(list(selected),dtype=int))
        if not len(candidates):
            return []
        # Half exploit event activity and half explore the remaining pool.
        take=min(count,len(candidates))
        exploit=(take+1)//2
        top=candidates[np.argpartition(self.score[candidates],-exploit)[-exploit:]]
        remainder=np.setdiff1d(candidates,top,assume_unique=False)
        explore=self.rng.choice(remainder,take-exploit,replace=False) if take>exploit else []
        return [int(x) for x in np.concatenate([np.asarray(top,dtype=int),
                                                np.asarray(explore,dtype=int)])]

    def run(self):
        self.archive=[]
        selected=set()
        branch=0
        while True:
            if len(selected)>=self.budget:
                selected=set(); branch+=1
            limit=getattr(self,'unique_limit',self.pop_size*(self.generations+1))
            remaining=max(1,limit-len(self.cache))
            steps=max(1,self.budget-len(selected))
            batch=max(1,min(16,int(np.ceil(remaining/steps))))
            proposals=[]
            for node in self._new_proposals(selected,batch*2):
                genes=np.zeros(self.n,dtype=np.uint8)
                genes[list(selected|{node})]=1
                if genes.tobytes() in self.cache:
                    continue
                proposals.append(self.evaluate(genes))
                if len(proposals)>=batch:
                    break
            if not proposals:
                # Start another stochastic prefix when a deterministic branch
                # has exhausted its unseen proposals.
                selected=set()
                node=int(self.rng.choice(self.node_pool))
                genes=np.zeros(self.n,dtype=np.uint8); genes[node]=1
                proposals=[self.evaluate(genes)]
            best=max(proposals,key=lambda c:(self.welfare_cache[c.genes.tobytes()],
                                             c.fitness[0],c.fitness[1]))
            selected=set(np.flatnonzero(best.genes))
            self.archive=trim_archive(self.archive+proposals,self.archive_size)
