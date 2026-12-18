"""Audit all paired jobs, then compute pooled indicators and Holm tests."""
from benchmark8 import np,json,out,names,methods,path,load,freeze,sha
from imexp.metrics import hypervolume_min,igd_plus,nondominated
from scipy.stats import wilcoxon
from itertools import combinations
import pandas as pd

def directed(x,ref):
    diff=np.maximum(x[None,:,:]-ref[:,None,:],0.)
    return np.sqrt((diff**2).sum(2).min(1)).mean()

def summarize(ds):
    records=[]
    jobs=[]
    net=load(ds)
    sizes=np.bincount(net.groups)
    for r in range(30):
        p=path(ds,r)
        j=json.loads(p.read_text())
        assert j['dataset']==ds and j['run']==r and j['seed']==21614400+1000*names.index(ds)+r
        assert set(j['methods'])==set(methods)
        gate=j['methods']['MO-MSA']['enabled']
        jobs.append(dict(dataset=ds,run=r,seed=j['seed'],gate=gate,sha256=sha(p),
                         seconds=j['wall_seconds'],validation_shared_seconds=j['validation_shared_seconds']))
        for name in methods:
            a=j['methods'][name]
            assert 1<=len(a['sets'])==len(a['scores'])<=20 and a['unique']==336
            assert len(set(map(tuple,a['sets'])))==len(a['sets'])
            for s in a['sets']:
                assert 1<=len(s)==len(set(s))<=20 and min(s)>=0 and max(s)<net.n
            scores=np.asarray(a['scores'])
            k=np.array(list(map(len,a['sets'])))
            assert np.isfinite(scores).all() and np.min(scores[:,0]-k)>=0
            assert np.all((scores[:,1:]>=0)&(scores[:,1:]<=1+1e-12))
            np.testing.assert_allclose(scores[:,2:]@sizes,scores[:,0],atol=1e-9)
            points=np.column_stack((1-scores[:,0]/net.n,k/20,1-scores[:,1]))
            row=dict(dataset=ds,run=r,seed=j['seed'],method=name,points=points,
                search_seconds=a['search_seconds'],unique=a['unique'],proposals=a['proposals'],
                representatives=len(k),sizes=len(np.unique(k)),gate=gate)
            for b in (1,5,10,15,20):
                if (k<=b).any():
                    i=np.argmax(np.where(k<=b,scores[:,0],-1))
                    row[f'spread_at_{b}']=scores[i,0]
                    row[f'jain_at_{b}']=scores[i,1]
            records.append(row)
    ref=-nondominated(-np.unique(np.vstack([row['points'] for row in records]),axis=0))
    np.save(out/(ds+'_reference.npy'),ref)
    for row in records:
        x=row.pop('points')
        row['hv']=hypervolume_min(x,np.full(3,1.1))
        row['igd_plus']=directed(x,ref)
        if row['run']==0:
            np.testing.assert_allclose(row['igd_plus'],igd_plus(x,ref),atol=1e-14)
    df=pd.DataFrame(records)
    tests=[]
    for m,sign in [('hv',1),('igd_plus',-1)]:
        table=df.pivot(index='run',columns='method',values=m)
        rng=np.random.default_rng(950000+names.index(ds))
        indices=rng.integers(0,30,(10000,30))
        family=[]
        for a,b in combinations(methods,2):
            gain=sign*(table[a]-table[b]).to_numpy()
            p=float(wilcoxon(gain,alternative='two-sided').pvalue) if np.any(gain) else 1.
            lo,hi=np.quantile(gain[indices].mean(1),[.025,.975])
            family.append(dict(dataset=ds,metric=m,a=a,b=b,gain=gain.mean(),ci_low=lo,ci_high=hi,
                wins=int(sum(gain>0)),ties=int(sum(gain==0)),losses=int(sum(gain<0)),p=p))
        last=0.
        for i,test in enumerate(sorted(family,key=lambda t:t['p'])):
            last=max(last,min(1.,test['p']*(len(family)-i)))
            test['holm']=last
            test['result']=('win' if test['gain']>0 else 'loss') if last<.05 else 'ns'
        tests.extend(family)
    print(ds,len(ref),sum(j['gate'] for j in jobs),flush=True)
    return df,pd.DataFrame(tests),pd.DataFrame(jobs)

def main():
    freeze()
    assert len(list((out/'jobs').glob('*/*.json')))==270
    df,tests,audit=[pd.concat(parts,ignore_index=True) for parts in zip(*(summarize(d) for d in names))]
    assert audit.seed.nunique()==270 and len(df)==2160 and len(tests)==504
    assert not set(audit.seed)&set(audit.seed+100000)
    means=df.groupby(['dataset','method'],sort=False)[['hv','igd_plus','search_seconds','representatives','sizes',
          'spread_at_1','spread_at_5','spread_at_10','spread_at_15','spread_at_20',
          'jain_at_1','jain_at_5','jain_at_10','jain_at_15','jain_at_20']].agg(['mean','std'])
    means.columns=['_'.join(k) for k in means.columns]
    ranks=pd.DataFrame(index=means.index)
    for metric in ['hv','igd_plus']:
        ranks[metric]=means[metric+'_mean'].groupby(level=0).rank(ascending=metric!='hv',method='average')
    ranks.to_csv(out/'network_ranks.csv')
    averages=[]
    for label,networks in [('main',names[:6]),('extension',names[6:]),('all',names)]:
        subset=ranks.loc[ranks.index.get_level_values('dataset').isin(networks)]
        averages.append(subset.groupby('method',sort=False).mean().add_prefix(label+'_'))
    ranking=pd.concat(averages,axis=1)
    ranking.to_csv(out/'ranks.csv')
    print(ranking.round(3))
    for name,frame in [('run_metrics',df),('paired_tests',tests),('audit',audit),('means',means.reset_index()),
                       ('contrasts',tests[tests.a=='MO-MSA'])]:
        frame.to_csv(out/(name+'.csv'),index=False)
    print(tests[tests.a=='MO-MSA'].groupby(['b','metric','result']).size().unstack(fill_value=0))

if __name__=='__main__':
    main()
