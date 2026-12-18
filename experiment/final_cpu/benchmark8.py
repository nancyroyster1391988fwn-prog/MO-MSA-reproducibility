"""Formal paired CPU study. Run from repo root via .venv-baselines/Scripts/python.exe experiment/qa_formal.py"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import time,hashlib,random,platform
from concurrent.futures import ProcessPoolExecutor,as_completed
from qa_compare import (np,ct,base,repo,data,arr,network,Live,Prefix,MOMSA8,
                        run_unique_budget,representatives,FIMMWelfareMultiobjective,json)
from imexp.momsa7 import NoDeficitInit
from imexp.domain_baselines import FIMMOGAPlusMultiobjective
from pathlib import Path
from importlib.metadata import version
from functools import lru_cache

out=base/'results/benchmark8_30'
names=['sbm_4groups_balanced','sbm_4groups_imbalanced',
       'sbm_6groups_temporal_heterogeneous','sbm_6groups_moderate_imbalance',
       'sbm_6groups_extreme_imbalance','mathoverflow','askubuntu','superuser',
       'reddit_hyperlinks_body']
batch=ct.CDLL(str(base/'qa_batch.dll')).batch
batch.argtypes=[ct.c_int]*3+[np.ctypeslib.ndpointer(np.uint64,flags='C_CONTIGUOUS')]+[arr]*4
batch.restype=None

from imexp.pymoo_baselines import MOEADBinary, SPEA2Binary, NSGA3Binary
from imexp.domain_baselines import CEAFIMMultiobjective, SetMOGWOMultiobjective

methods = {
    'MO-MSA': Prefix,
    'MOEA/D': MOEADBinary,
    'SPEA2': SPEA2Binary,
    'NSGA-III': NSGA3Binary,
    'CEA': CEAFIMMultiobjective,
    'SetMOGWO': SetMOGWOMultiobjective,
    'FIMMOGA++': FIMMOGAPlusMultiobjective,
    'Welfare': FIMMWelfareMultiobjective,
}

def scores(ev,sets):
    n=ev.network.n
    values=[]
    for i in range(0,len(sets),64):
        chunk=sets[i:i+64]
        init=np.zeros(n,dtype=np.uint64)
        for j,s in enumerate(chunk):
            init[list(s)] |= np.uint64(1<<j)
        counts=np.zeros((ev.reps,len(chunk),8),dtype='i')
        batch(n,ev.reps,len(chunk),init,ev.off,ev.edges,ev.group_index,counts)
        rates=counts[:,:,:len(ev.sizes)]/ev.sizes
        fair=rates.sum(2)**2/(len(ev.sizes)*(rates**2).sum(2))
        values.append(np.column_stack((counts.sum(2).mean(0),fair.mean(0),rates.mean(0))))
    return np.vstack(values)

load=lru_cache(maxsize=9)(network)
def check():
    for ds in names:
        net=load(ds)
        ev=Live(net,6,4491021)
        rng=np.random.default_rng(116)
        sets=[rng.choice(net.n,1+i%20,replace=False) for i in range(68)]
        for s,a in zip(sets,scores(ev,sets)):
            b=ev.evaluate(s)
            np.testing.assert_allclose(a,[*b[:2],*ev.last_group_mean_rates],rtol=1e-12)
    print('Batch verification passed',flush=True)

def path(ds,r):
    return out/'jobs'/ds/f'{r:02}.json'

def trial(ds,r):
    seed=21614400+1000*names.index(ds)+r
    p=path(ds,r)
    p.parent.mkdir(parents=True,exist_ok=True)
    net=load(ds)
    t=time.perf_counter()
    ev=Live(net,64,seed)
    results={}
    order=list(methods)
    random.Random(seed).shuffle(order)
    for name in order:
        np.random.seed(seed)
        random.seed(seed)
        start=time.perf_counter()
        opt=methods[name](ev,21,15,20,seed,100)
        front=run_unique_budget(opt,336)
        assert len(opt.cache)==336 and opt.budget_status=='complete'
        sets=[np.flatnonzero(c.genes).tolist() for c in representatives(front,20,net.n,20)]
        results[name]=dict(sets=sets,enabled=getattr(opt,'enabled',None),
            unique=len(opt.cache),proposals=opt.proposal_count,search_seconds=time.perf_counter()-start)
    gate=results['MO-MSA']['enabled']
    sets=list(dict.fromkeys(tuple(s) for row in results.values() for s in row['sets']))
    start=time.perf_counter()
    means=sum(scores(Live(net,128,stream),sets)/8 for stream in np.random.SeedSequence(seed+100000).spawn(8))
    lookup=dict(zip(sets,means.tolist()))
    for row in results.values():
        row['scores']=[lookup[tuple(s)] for s in row['sets']]
    job=dict(dataset=ds,seed=seed,run=r,methods=results,validation_shared_seconds=time.perf_counter()-start,
             wall_seconds=time.perf_counter()-t)
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(job))
    tmp.replace(p)
    return ds,r,gate,round(job['wall_seconds'],1)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def freeze():
    out.mkdir(parents=True,exist_ok=True)
    manifest=repo/'data'/'MANIFEST.json'
    tracked={row['path']:row['sha256'] for row in json.loads(manifest.read_text())['files']}
    for ds in names:
        section='extensions' if ds in {'askubuntu','superuser','reddit_hyperlinks_body'} else 'main'
        rel=f'prepared/{section}/{ds}.npz'
        assert sha(repo/'data'/rel)==tracked[rel]
    files=['benchmark8.py','qa_compare.py','qa_batch.cpp','qa_batch.dll','qa_scan.dll','stack_scan.cpp']
    protocol=dict(methods=list(methods),datasets=names,seed_start=21614400,stride=1000,runs=30,
        validation_offset=100000,search=64,validation=1024,population=21,archive=100,limit=336,
        representatives=20,budget=20,device='CPU',python=platform.python_version(),
        versions={p:version(p) for p in ('numpy','scipy','pymoo','pandas','networkx')},
        sha256={f:sha(base/f) for f in files},data_manifest=sha(manifest),
        reference='pool all 8 methods and all 30 runs per dataset, HV ref=1.1 each',
        stats='two-sided paired Wilcoxon, Holm across all 28 pairs per network and metric; all ties p=1')
    p=out/'protocol.json'
    if p.exists():
        assert json.loads(p.read_text())==protocol
    else:
        p.write_text(json.dumps(protocol,indent=2))

if __name__=='__main__':
    freeze()
    check()
    tasks=[(ds,r) for r in range(30) for ds in sorted(names,key=lambda d:-load(d).m) if not path(ds,r).exists()]
    with ProcessPoolExecutor(6) as pool:
        jobs=[pool.submit(trial,*task) for task in tasks]
        for i,job in enumerate(as_completed(jobs)):
            print(i+1,job.result(),flush=True)
