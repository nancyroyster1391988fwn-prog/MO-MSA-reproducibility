
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d import Axes3D

root=Path(__file__).resolve().parents[2]
data=root/'data'/'prepared'
jobs=Path(__file__).resolve().parent/'results'/'benchmark8_30'/'jobs'
names=['sbm_4groups_balanced','sbm_4groups_imbalanced','sbm_6groups_temporal_heterogeneous',
       'sbm_6groups_moderate_imbalance','sbm_6groups_extreme_imbalance','mathoverflow']
labels=['SBM-4-Balanced','SBM-4-Imbalanced','SBM-6-Temporal',
        'SBM-6-Moderate','SBM-6-Extreme','MathOverflow']
methods=['MO-MSA','MOEA/D','SPEA2','NSGA-III','CEA','SetMOGWO','FIMMOGA++','Welfare']
display=['MO-MSA','MOEA/D','SPEA2','NSGA-III','CEA','SetMOGWO','FIMMOGA++','Welfare']
colors=['#c62828','#1565c0','#2e7d32','#6a1b9a','#ef6c00','#00838f','#8e24aa','#455a64']
markers=['o','s','^','X','D','P','*','v']

def points(ds,method):
    rows=[]
    section='extensions' if ds in {'askubuntu','superuser','reddit_hyperlinks_body'} else 'main'
    n=int(np.load(data/section/(ds+'.npz'))['groups'].size)
    for path in sorted((jobs/ds).glob('*.json')):
        item=json.loads(path.read_text())['methods'][method]
        for seed,score in zip(item['sets'],item['scores']):
            spread,fair=score[:2]
            rows.append([spread/n,fair,1-len(seed)/20])
    x=np.asarray(rows)
    # Keep the non-dominated part of each method across all runs.
    keep=np.ones(len(x),bool)
    for i in range(len(x)):
        if keep[i]:
            keep[i]=not np.any(np.all(x>=x[i],axis=1)&np.any(x>x[i],axis=1))
    x=x[keep]
    if len(x)>180:
        # deterministic equal-order thinning preserves the visible envelope
        x=x[np.linspace(0,len(x)-1,180,dtype=int)]
    return x

plt.rcParams.update({'font.family':'DejaVu Sans','axes.titlesize':13,'axes.labelsize':9})
fig=plt.figure(figsize=(15.6,12.0),dpi=220)
for panel,(ds,label) in enumerate(zip(names,labels),1):
    ax=fig.add_subplot(2,3,panel,projection='3d')
    for m,c,mark in zip(methods,colors,markers):
        x=points(ds,m)
        if len(x):
            ax.scatter(x[:,0],x[:,1],x[:,2],s=9 if m!='MO-MSA' else 16,
                       c=c,marker=mark,alpha=.62 if m!='MO-MSA' else .82,
                       linewidths=.25,depthshade=False)
    ax.set_title(f'({chr(96+panel)}) {label}',pad=2)
    ax.set_xlabel('Spread / n',labelpad=4)
    ax.set_ylabel('Jain fairness',labelpad=4)
    ax.set_zlabel('1 − seed cost / B',labelpad=4)
    ax.view_init(elev=24,azim=-62)
    ax.grid(True,alpha=.25)
    ax.set_box_aspect((1.1,1,0.85))
fig.suptitle('Validated Pareto Fronts under Equal Evaluation Budgets',fontsize=17,y=.98)
legend=[Line2D([0],[0],marker=mk,color='none',markerfacecolor=c,
               markeredgecolor=c,markersize=7,label=m)
        for m,c,mk in zip(display,colors,markers)]
fig.legend(handles=legend,loc='lower center',ncol=4,frameon=False,
           bbox_to_anchor=(.5,.006),fontsize=9)
fig.subplots_adjust(left=.02,right=.98,top=.94,bottom=.09,wspace=.03,hspace=.05)
out=root/'paper/figures'
fig.savefig(out/'pareto_fronts_formal.pdf',bbox_inches='tight')
fig.savefig(out/'pareto_fronts_formal.png',bbox_inches='tight',dpi=260)
print(out/'pareto_fronts_formal.pdf')
