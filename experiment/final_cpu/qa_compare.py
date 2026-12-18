"""Strict-time CPU evaluator shared by the final studies."""
import ctypes as ct
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np

base = Path(__file__).resolve().parent
repo = base.parents[1]
data = base
sys.path.insert(0, str(repo/'experiment'))
from imexp.momsa8 import MOMSA8
from imexp.momsa9 import representatives
from imexp.domain_baselines import FIMMWelfareMultiobjective
from imexp.baseline_protocol import run_unique_budget
from imexp.metrics import hypervolume_min, igd_plus, nondominated

scan = ct.CDLL(str(base/('qa_scan.dll' if sys.platform=='win32' else 'qa_scan.so'))).scan
arr = np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')
scan.argtypes = [ct.c_int]*3+[arr]*5
scan.restype = None

class Live:
    fairness_available = True

    def __init__(self, net, reps, seed):
        self.network = net
        self.group_index = net.groups
        self.sizes = np.bincount(net.groups)
        assert len(self.sizes)<=8 and min(self.sizes)>0
        self.reps = reps
        rng = np.random.default_rng(seed)
        total = net.m*reps
        p = float(net.probability[0])
        idx = rng.geometric(p, size=int(total*p*1.02)+1024).cumsum()-1
        while idx[-1]<total:
            idx = np.r_[idx,idx[-1]+rng.geometric(p,size=4096).cumsum()]
        idx = idx[idx<total]
        self.off = np.searchsorted(idx,np.arange(reps+1,dtype=np.int64)*net.m).astype('i')
        idx %= net.m
        self.edges = np.empty((len(idx),3),dtype='i')
        for i,x in enumerate([net.source,net.target,net.time]):
            self.edges[:,i] = x[idx]

    def evaluate(self,nodes):
        assert len(nodes) and min(nodes)>=0 and max(nodes)<self.network.n
        counts = np.zeros((self.reps,8),dtype='i')
        scan(self.network.n,self.reps,len(nodes),np.array(nodes,dtype='i'),
             self.off,self.edges,self.group_index,counts)
        rates = counts[:,:len(self.sizes)]/self.sizes
        self.last_group_mean_rates = rates.mean(0)
        spread = counts.sum(1)
        fair = rates.sum(1)**2/(len(self.sizes)*(rates**2).sum(1))
        return spread.mean(),fair.mean(),spread.std(ddof=1)/np.sqrt(self.reps),fair.std(ddof=1)


class Prefix(MOMSA8):
    """Continue high-reach sets alongside the original fair adjacent search."""
    def initialize(self):
        pop = super().initialize()
        self.enabled = any(c.fitness[1]==-1 and c.fitness[0]>=.1*self.n
                           and c.fitness[2]>=.97 for c in pop) if self.group_aware else False
        self.enabled = self.enabled or getattr(self,'force',False)
        if not self.enabled:
            return pop
        net = self.ev.network
        u,v = net.source,net.target
        deg = lambda x: np.bincount(x,minlength=self.n)
        # Downweight destinations with many independent chances of being reached.
        miss = np.exp(np.bincount(v,weights=np.log1p(-net.probability),minlength=self.n))
        residual = miss+np.bincount(u,weights=net.probability*miss[v],minlength=self.n)
        orders = [np.argsort(-s,kind='stable') for s in
                  (deg(u)+deg(v),residual,deg(u[:max(1,len(u)//10)]))]
        parent = np.zeros(self.n,dtype=np.uint8)
        for k in range(1,self.budget+1):
            options = []
            for order,count in zip(orders,getattr(self,'quotas',(6,4,2))):
                if count==0:
                    continue
                for node in order:
                    if not parent[node] and node not in options:
                        options.append(node)
                        count -= 1
                        if count==0:
                            break
            for node in options:
                genes = parent.copy()
                genes[node] = 1
                self.evaluate(genes)
            layer = (c for c in self.cache.values() if c.fitness[1]==-k)
            parent = max(layer,key=lambda c:c.fitness[0]/self.n+.25*c.fitness[2]).genes
        return pop


def network(ds):
    section = 'extensions' if ds in {'askubuntu','superuser','reddit_hyperlinks_body'} else 'main'
    prepared = repo/'data'/'prepared'/section/(ds+'.npz')
    with np.load(prepared) as x:
        net = SimpleNamespace(**{k:x[k] for k in x.files})
    net.n,net.m = len(net.groups),len(net.source)
    net.groups = net.groups.astype('i')
    assert np.all(net.rating>=0) and np.all(net.probability==net.probability[0])
    assert np.all(np.diff(net.time)>=0) and np.array_equal(net.time,net.time.astype('i'))
    assert net.time.min()>=0 and all(x.min()>=0 and x.max()<net.n for x in (net.source,net.target))
    return net


methods = {'MO-MSA':MOMSA8,'Prefix':Prefix,'Welfare':FIMMWelfareMultiobjective}
targets = ['askubuntu','superuser','mathoverflow']
datasets = sorted(p.stem for p in (data/'inputs').glob('*.npz'))

def trial(net,seed):
    ev = Live(net,64,seed)
    result = {}
    for name,cls in methods.items():
        opt = cls(ev,21,15,20,seed,100)
        front = run_unique_budget(opt,336)
        assert len(opt.cache)==336
        sets = [np.flatnonzero(c.genes).tolist() for c in representatives(front,20,net.n,20)]
        result[name] = dict(sets=sets,enabled=getattr(opt,'enabled',None),evaluations=len(opt.cache))
    nodes = {tuple(s):np.zeros(2) for row in result.values() for s in row['sets']}
    for stream in np.random.SeedSequence(seed+100000).spawn(8):
        val = Live(net,128,stream)
        for s in nodes:
            nodes[s] += np.array(val.evaluate(s)[:2])/8
        del val
    for row in result.values():
        row['points'] = [[1-nodes[tuple(s)][0]/net.n,len(s)/20,1-nodes[tuple(s)][1]] for s in row['sets']]
    return result


def run(start,count,ds):
    out = base/'results/qa_prefix'/f'{start}_{count}'/ds
    out.mkdir(parents=True,exist_ok=True)
    net = network(ds)
    rows = {}
    for i in range(start,start+count):
        seed = 17614400+1000*datasets.index(ds)+i
        path = out/f'{seed}.json'
        if not path.exists():
            result = trial(net,seed)
            path.write_text(json.dumps(result))
        rows[seed] = json.loads(path.read_text())
        print(ds,seed,rows[seed]['Prefix']['enabled'],flush=True)
    ref = -nondominated(-np.unique(np.vstack([r['points'] for a in rows.values() for r in a.values()]),axis=0))
    with (out/'metrics.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['seed','method','hv','igd_plus'])
        for name in methods:
            values = []
            for seed,a in rows.items():
                x = np.array(a[name]['points'])
                values.append([hypervolume_min(x,np.full(3,1.1)),igd_plus(x,ref)])
                w.writerow([seed,name,*values[-1]])
            print(ds,name,np.mean(values,axis=0),flush=True)

if __name__=='__main__':
    for ds in sys.argv[3:] or targets:
        run(int(sys.argv[1]),int(sys.argv[2]),ds)
