"""Explicit three-objective TIC adaptations; NOT original-paper reproductions.

CEA-FIM: Ma et al., doi:10.1109/TETC.2024.3403891, Algorithms 1--4.
SetMOGWO: Razaghi et al., On the Group-Fairness-Aware Influence
Maximization in Social Networks, Algorithm 1; upstream mroayaei/setMOGWO.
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
