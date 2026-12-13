"""Checkpointed, frozen multi-dataset benchmark. Run --prepare then --start.

Worker results are atomic JSON files; aggregation only uses complete datasets.
No favorable-method filtering or random search-budget top-ups are performed.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parent
DEFAULT=ROOT/'results/runs/sbm_30'
METHODS=['MOEA/D','SPEA2','NSGA-III','CEA-FIM-MO-TIC','SetMOGWO-MO-TIC','MO-MSA-v3','MO-MSA-v4','NSGA-II','Random','Degree-Sweep']


def stamp():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path,value):
    path=Path(path)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(tmp,path)


def prepare(out):
    import numpy as np
    import pandas as pd
    import importlib.metadata
    sys.path.insert(0,str(ROOT))
    from imexp.data import load_network, load_group_labels
    if (out/'protocol.json').exists():
        raise RuntimeError('Protocol already exists; use --start to resume, or choose a fresh --out')
    out.mkdir(parents=True,exist_ok=True)
    (out/'inputs').mkdir(exist_ok=True)
    specs=[]
    names=['sbm_4groups_balanced','sbm_4groups_imbalanced','sbm_6groups_temporal_heterogeneous','sbm_6groups_moderate_imbalance','sbm_6groups_extreme_imbalance']
    for name in names:
        folder=ROOT.parent/'data/temporal_sbm'
        specs.append((name,'sbm',folder/(name+'.txt'),folder/(name+'_groups.csv')))
    datasets=[]
    for name,kind,data,labels in specs:
        net=load_network(data,kind,.1)
        mapping=pd.read_csv(labels,dtype=str)
        assert mapping.iloc[:,0].is_unique
        groups=dict(zip(mapping.iloc[:,0],mapping.iloc[:,1]))
        missing=set(net.node_ids)-set(groups)
        if missing:
            raise RuntimeError(f'{name}: {len(missing)} event nodes lack group labels')
        nodes=list(net.node_ids)
        extra=sorted(set(groups)-set(nodes),key=lambda x:int(x))
        # SBM labels specify all simulated nodes; preserve isolated ones.
        # SBM labels specify all simulated nodes; preserve isolated ones.
        nodes=sorted(set(nodes)|set(groups),key=lambda x:int(x))
        new_index={n:i for i,n in enumerate(nodes)}
        remap=np.array([new_index[n] for n in net.node_ids])
        _,gi=np.unique(np.array([groups[n] for n in nodes]),return_inverse=True)
        filename=f'inputs/{name}.npz'
        np.savez_compressed(out/filename,node_ids=np.array(nodes),source=remap[net.source],target=remap[net.target],time=net.time,probability=net.probability,rating=net.rating,groups=gi)
        datasets.append(dict(name=name,kind=kind,prepared=filename,nodes=len(nodes),events=net.m,group_sizes=np.bincount(gi).tolist(),isolated_labeled_nodes_added=len(extra),data_sha256=digest(data),labels_sha256=digest(labels),prepared_sha256=digest(out/filename)))
    frozen=out/'frozen'
    shutil.copytree(ROOT/'imexp',frozen/'imexp',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(Path(__file__),out/'runner_snapshot.py')
    protocol=dict(created_at=stamp(),runs=30,methods=METHODS,datasets=datasets,population=21,budget=20,unique_limit=336,search_cascades=64,final_cascades=1024,archive_size=100,validation_front_size=20,seed_start=914400,workers=2,torch_threads=2,
        metrics='natural fixed bounds spread/n, seed_size/budget, fairness/1; HV min reference=(1.1,1.1,1.1); empirical IGD+ reference pooled within each complete dataset',
        statistics='paired Wilcoxon, Holm over all 45 algorithm pairs per dataset per metric (HV and IGD+); bootstrap across algorithm/MC seeds conditional on each graph; descriptive dataset ranks; no cross-dataset raw-HV pooling',
        degree='unweighted event out-degree ranking, ascending node-index ties; evaluate every prefix k=1..20; cheap reference, not equal-cost optimizer; seed sets deterministic across repeats',
        runtime='two concurrent workers, two torch threads each; walltimes are descriptive, not a controlled serial speed benchmark',
        scope='five controlled temporal SBM networks; synthetic structural-group benchmark only, not demographic fairness evidence',
        source_sha256={p.name:digest(p) for p in (frozen/'imexp').glob('*.py')},runner_sha256=digest(out/'runner_snapshot.py'),packages={n:importlib.metadata.version(n) for n in ['numpy','pandas','scipy','torch','pymoo','networkx']})
    atomic_json(out/'protocol.json',protocol)
    atomic_json(out/'status.json',dict(state='prepared',completed=0,total=len(datasets)*30*len(METHODS),updated_at=stamp()))
    print(json.dumps(datasets,indent=2))


_CACHE={}


def work(out_string,job):
    out=Path(out_string)
    p=json.loads((out/'protocol.json').read_text())
    sys.path.insert(0,str(out/'frozen'))
    import numpy as np
    import torch
    torch.set_num_threads(p['torch_threads'])
    from imexp.data import TemporalNetwork
    from imexp.gpu import CUDACascadeEvaluator
    from imexp.algorithms import MOMSA3,MOMSA4,NSGA2,RandomSearch,Optimizer,environmental_selection,trim_archive
    from imexp.pymoo_baselines import MOEADBinary,SPEA2Binary,NSGA3Binary
    from imexp.domain_baselines import CEAFIMMultiobjective,SetMOGWOMultiobjective
    from imexp.baseline_protocol import run_unique_budget
    ds,run,name=job
    spec=p['datasets'][ds]
    cache_key=(str(out),ds)
    if cache_key not in _CACHE:
        _CACHE.clear()
        with np.load(out/spec['prepared']) as x:
            net=TemporalNetwork(x['node_ids'].tolist(),x['source'],x['target'],x['time'],x['probability'],x['rating'],spec['kind'])
            groups=x['groups'].copy()
        _CACHE[cache_key]=(net,groups)
    net,groups=_CACHE[cache_key]
    seed=p['seed_start']+ds*1000+run
    start=time.perf_counter()
    ev=CUDACascadeEvaluator(net,groups,p['search_cascades'],seed,'cpu',True)
    classes={'MOEA/D':MOEADBinary,'SPEA2':SPEA2Binary,'NSGA-III':NSGA3Binary,'CEA-FIM-MO-TIC':CEAFIMMultiobjective,'SetMOGWO-MO-TIC':SetMOGWOMultiobjective,'MO-MSA-v3':MOMSA3,'MO-MSA-v4':MOMSA4,'NSGA-II':NSGA2,'Random':RandomSearch}
    if name=='Degree-Sweep':
        opt=Optimizer(ev,p['population'],15,p['budget'],seed,p['archive_size'])
        degrees=np.bincount(net.source,minlength=net.n)
        ranking=np.lexsort((np.arange(net.n),-degrees))
        genes=np.zeros(net.n,dtype=np.uint8)
        for node in ranking[:p['budget']]:
            genes[node]=1
            opt.evaluate(genes)
        front=trim_archive(list(opt.cache.values()),p['archive_size'])
        status='cheap_reference'
    else:
        opt=classes[name](ev,p['population'],p['unique_limit']//p['population']-1,p['budget'],seed,p['archive_size'])
        front=run_unique_budget(opt,p['unique_limit'])
        status=opt.budget_status
    search_seconds=time.perf_counter()-start
    representatives=environmental_selection(front,p['validation_front_size'])
    final=CUDACascadeEvaluator(net,groups,p['final_cascades'],seed+100000,'cpu',True)
    records=[]
    for i,c in enumerate(representatives):
        nodes=np.flatnonzero(c.genes)
        spread,fair,se,_=final.evaluate(nodes)
        assert 1<=len(nodes)<=p['budget'] and spread+1e-6>=len(nodes)
        records.append(dict(solution=i,seed_size=len(nodes),spread=spread,spread_se=se,fairness=fair,minimum=final.last_min_group_reach,gap=final.last_group_coverage_gap,seed_nodes=[net.node_ids[n] for n in nodes],group_coverage=final.last_group_mean_rates.tolist()))
    result=dict(dataset=spec['name'],dataset_index=ds,run=run,algorithm=name,seed=seed,status=status,unique_evaluations=len(opt.cache),proposals=opt.proposal_count,search_seconds=search_seconds,total_seconds=time.perf_counter()-start,solutions=records,search_front=[dict(seed_nodes=[net.node_ids[n] for n in np.flatnonzero(c.genes)],fitness=c.fitness.tolist()) for c in front],protocol_sha256=digest(out/'protocol.json'),finished_at=stamp())
    path=result_path(out,job,p)
    path.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(path,result)
    return dict(job=list(job),seconds=result['total_seconds'],status=status)


def result_path(out,job,p):
    ds,run,name=job
    return out/'jobs'/p['datasets'][ds]['name']/f'{run:02d}_{name.replace("/","_")}.json'


def valid_result(out,job,p):
    path=result_path(out,job,p)
    if not path.exists():
        return False
    r=json.loads(path.read_text())
    if r['protocol_sha256']!=digest(out/'protocol.json') or not r['solutions']:
        raise RuntimeError(f'Invalid or mismatched checkpoint: {path}')
    return True


def aggregate_dataset(out,ds,p):
    import numpy as np
    import pandas as pd
    from scipy.stats import wilcoxon
    sys.path.insert(0,str(out/'frozen'))
    from imexp.metrics import nondominated,hypervolume_min,igd_plus
    results=[json.loads(result_path(out,(ds,r,m),p).read_text()) for r in range(p['runs']) for m in p['methods']]
    n=p['datasets'][ds]['nodes']
    vectors={}
    for r in results:
        vectors[(r['run'],r['algorithm'])]=np.array([[1-s['spread']/n,s['seed_size']/p['budget'],1-s['fairness']] for s in r['solutions']])
    ref=-nondominated(-np.unique(np.vstack(list(vectors.values())),axis=0))
    rows=[]
    for r in results:
        f=vectors[(r['run'],r['algorithm'])]
        rows.append({k:r[k] for k in ['run','algorithm','status','unique_evaluations','proposals','search_seconds','total_seconds']}|dict(hv=hypervolume_min(f,np.full(3,1.1)),igd_plus=igd_plus(f,ref)))
    folder=out/'summaries'/p['datasets'][ds]['name']
    folder.mkdir(parents=True,exist_ok=True)
    d=pd.DataFrame(rows)
    d.to_csv(folder/'run_metrics.csv',index=False)
    d.groupby('algorithm')[['hv','igd_plus','search_seconds','total_seconds']].agg(['mean','std','median']).to_csv(folder/'summary.csv')
    tests=[]
    for metric in ['hv','igd_plus']:
        wide=d.pivot(index='run',columns='algorithm',values=metric)
        pairs=[]
        for i,a in enumerate(wide.columns):
            for b in wide.columns[i+1:]:
                delta=(wide[a]-wide[b]).to_numpy()
                probability=1. if np.allclose(delta,0,rtol=0,atol=0) else float(wilcoxon(delta).pvalue)
                rng=np.random.default_rng(102030+ds*100+i)
                boot=delta[rng.integers(len(delta),size=(10000,len(delta)))].mean(1)
                lo,hi=np.quantile(boot,[.025,.975])
                pairs.append(dict(metric=metric,a=a,b=b,p_value=probability,mean_a_minus_b=float(delta.mean()),ci_low=float(lo),ci_high=float(hi),n=len(delta)))
        running=0.
        for rank,index in enumerate(np.argsort([x['p_value'] for x in pairs])):
            running=max(running,min(1.,(len(pairs)-rank)*pairs[index]['p_value']))
            pairs[index]['holm_p']=running
        tests.extend(pairs)
    pd.DataFrame(tests).to_csv(folder/'paired_tests.csv',index=False)
    atomic_json(folder/'audit.json',dict(combinations=len(rows),budget_status=d.groupby(['algorithm','status']).size().reset_index(name='count').to_dict('records'),protocol_sha256=digest(out/'protocol.json'),finished_at=stamp()))


def aggregate_overall(out,p):
    import pandas as pd
    frames=[]
    for ds in p['datasets']:
        path=out/'summaries'/ds['name']/'run_metrics.csv'
        if not path.exists():
            continue
        d=pd.read_csv(path)
        means=d.groupby('algorithm')[['hv','igd_plus']].mean()
        means['hv_rank']=means.hv.rank(ascending=False)
        means['igd_rank']=means.igd_plus.rank(ascending=True)
        means['dataset']=ds['name']
        frames.append(means.reset_index())
    if frames:
        combined=pd.concat(frames,ignore_index=True)
        combined.to_csv(out/'summaries/dataset_means_and_ranks.csv',index=False)
        combined.groupby('algorithm')[['hv_rank','igd_rank']].mean().to_csv(out/'summaries/average_ranks.csv')


def run(out):
    import psutil
    p=json.loads((out/'protocol.json').read_text())
    for name,h in p['source_sha256'].items():
        if digest(out/'frozen/imexp'/name)!=h:
            raise RuntimeError('Frozen source changed: '+name)
    for ds in p['datasets']:
        if digest(out/ds['prepared'])!=ds['prepared_sha256']:
            raise RuntimeError('Frozen input changed: '+ds['name'])
    lock=out/'run.lock'
    if lock.exists():
        old=json.loads(lock.read_text())
        if psutil.pid_exists(old['pid']) and abs(psutil.Process(old['pid']).create_time()-old['created'])<.1:
            raise RuntimeError('Manager already running')
        lock.unlink()
    with lock.open('x') as f:
        json.dump(dict(pid=os.getpid(),created=psutil.Process().create_time()),f)
    # Round-robin datasets per seed produces early cross-dataset coverage.
    jobs=[(ds,r,m) for r in range(p['runs']) for ds in range(len(p['datasets'])) for m in p['methods']]
    completed={job for job in jobs if valid_result(out,job,p)}
    pending=iter([job for job in jobs if job not in completed])
    state=dict(state='running',manager_pid=os.getpid(),started_at=stamp(),total=len(jobs),completed=len(completed),failed=[],active=[],updated_at=stamp())
    summarized=set()
    try:
        with concurrent.futures.ProcessPoolExecutor(max_workers=p['workers']) as pool:
            active={}
            while True:
                while len(active)<p['workers']:
                    job=next(pending,None)
                    if job is None: break
                    active[pool.submit(work,str(out),job)]=job
                state.update(completed=len(completed),active=[list(j) for j in active.values()],updated_at=stamp())
                atomic_json(out/'status.json',state)
                if not active: break
                done,_=concurrent.futures.wait(active,timeout=5,return_when=concurrent.futures.FIRST_COMPLETED)
                for future in done:
                    job=active.pop(future)
                    try:
                        result=future.result()
                        completed.add(job)
                        print(json.dumps(result),flush=True)
                    except Exception as e:
                        state['failed'].append(dict(job=list(job),error=repr(e)))
                        print('FAILED',job,repr(e),flush=True)
                for ds in range(len(p['datasets'])):
                    if ds not in summarized and all((ds,r,m) in completed for r in range(p['runs']) for m in p['methods']):
                        aggregate_dataset(out,ds,p)
                        summarized.add(ds)
                        aggregate_overall(out,p)
        state.update(state='completed' if not state['failed'] else 'incomplete',completed=len(completed),active=[],finished_at=stamp(),updated_at=stamp())
        atomic_json(out/'status.json',state)
    except BaseException as e:
        state.update(state='interrupted',error=repr(e),updated_at=stamp())
        atomic_json(out/'status.json',state)
        raise
    finally:
        lock.unlink(missing_ok=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=DEFAULT)
    action=parser.add_mutually_exclusive_group(required=True)
    for name in ['prepare','start','run','status']:
        action.add_argument('--'+name,action='store_true')
    args=parser.parse_args()
    out=args.out.resolve()
    if args.prepare:
        prepare(out)
    elif args.run:
        run(out)
    elif args.status:
        print((out/'status.json').read_text())
    else:
        import psutil
        lock=out/'run.lock'
        if lock.exists():
            old=json.loads(lock.read_text())
            if psutil.pid_exists(old['pid']) and abs(psutil.Process(old['pid']).create_time()-old['created'])<.1:
                print('Already running:',old['pid'])
                return
        with (out/'manager.log').open('a',encoding='utf-8') as log:
            proc=subprocess.Popen([sys.executable,str(out/'runner_snapshot.py'),'--out',str(out),'--run'],stdin=subprocess.DEVNULL,stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0,start_new_session=os.name!='nt')
        print('Started manager PID',proc.pid)


if __name__=='__main__':
    main()
