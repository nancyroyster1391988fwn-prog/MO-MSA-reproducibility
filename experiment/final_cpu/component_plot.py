"""Render paired component effects and archive coverage from component30."""
from pathlib import Path
import os,json
root=Path(__file__).resolve().parents[2]
os.environ['MPLCONFIGDIR']=str(root/'tmp/mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

folder=root/'experiment/final_cpu/results/component30'
paper=root/'paper'
os.environ['MPLCONFIGDIR'] = str(root/'tmp/mpl')
(paper/'figures').mkdir(parents=True,exist_ok=True)
(paper/'generated').mkdir(parents=True,exist_ok=True)
ds=json.loads((folder/'protocol.json').read_text())['datasets']
labels=['Bal.','Imbal.','Temporal','Moderate','Extreme','MathO.','AskU.','SuperU.','Reddit']
methods=['Temporal','SetCross','Fair','Adj','Prefix','Selection']
effects=pd.read_csv(folder/'effects.csv').set_index(['dataset','b','metric'])
plt.rcParams.update({'pdf.fonttype':42,'font.size':10,'font.family':'DejaVu Sans'})
fig,axes=plt.subplots(2,1,figsize=(10.2,6.55))
fig.subplots_adjust(left=.156,right=.994,top=.91,bottom=.095,hspace=.52)
cmap=LinearSegmentedColormap.from_list('change',['#175990','#d1e7f5','#fffdfa','#f9d2bf','#af2638'])
for ax,metric,title in zip(axes,['hv','igd_plus'],['(a)  HV decrease (%)','(b)  IGD$^+$ increase (%)']):
    ax.set(xlim=(0,9),ylim=(6,0))
    ax.set_title(title,loc='left',fontsize=12,weight='bold',pad=6,color='#172e43')
    ax.set_xticks(np.arange(9)+.5,labels)
    ax.set_yticks(np.arange(6)+.5,['w/o '+m for m in methods])
    ax.tick_params(length=0,pad=5)
    ax.spines[:].set_visible(False)
    z=effects.xs(metric,level='metric').deterioration_pct
    scale=max(abs(z))
    for i,m in enumerate(methods):
        for j,d in enumerate(ds):
            row=effects.loc[(d,m,metric)]
            v=row.deterioration_pct
            x=np.arcsinh(v/(scale/30))/np.arcsinh(30)
            color='#dce1e6' if row.inactive else cmap(.5+.5*x)
            ax.add_patch(Rectangle((j,i),1,1,facecolor=color,edgecolor='white',lw=1.6))
            value=f'{v:+.2f}' if abs(v)<10 else f'{v:+.1f}'
            if abs(v)<.005:value=('<0.005' if v>0 else '>-0.005') if v else '0'
            label='—' if row.inactive else value+('*' if row.holm<.05 else '')
            ax.text(j+.5,i+.5,label,ha='center',va='center',fontsize=9.3,
                    color='white' if abs(x)>.69 and not row.inactive else '#13283a',
                    weight='bold' if row.holm<.05 else 'normal')
    ax.axvline(5,color='white',lw=3.5)
    ax.axvline(6,color='white',lw=3.5)
for x,c,t in [(.05,'#af2638','+  Worse after removal'),(.30,'#175990','−  Better after removal'),(.55,'#607080','—  Inactive'),(.73,'#172e43','*  Holm-adjusted p < 0.05')]:
    fig.text(x,.02,t,color=c,fontsize=10,weight='bold')
for ext in ['pdf','png']:
    fig.savefig(paper/'figures'/('component_effects.'+ext),dpi=240,bbox_inches='tight',pad_inches=.06)

jobs=[json.loads(f.read_text())['methods'] for f in sorted((folder/'jobs').glob('*/*.json'))]
assert len(jobs)==270
coverage={}
for m in ['MO-MSA','Selection']:
    coverage[m]=[100*np.mean([k in set(map(len,j[m]['sets'])) for j in jobs]) for k in range(1,21)]
pd.DataFrame(coverage,index=range(1,21)).to_csv(folder/'retention.csv',index_label='k')
print(pd.DataFrame(coverage).sum()/100)
lines=[]
for m,style in zip(coverage,['tealmark,mark=*','inkblue,dashed,mark=square*']):
    lines.append(r'\addplot[thick,mark size=1.6pt,'+style+'] coordinates {'+' '.join(f'({i},{v:.4f})' for i,v in enumerate(coverage[m],1))+'};')
(paper/'generated/component_retention.tex').write_text('\n'.join(lines),encoding='utf8')
from pathlib import Path
import json
root=Path(__file__).resolve().parents[2]
out=root/'paper/generated'
ds=json.loads((root/'experiment/final_cpu/results/component30/protocol.json').read_text())['datasets']
lines=[]
for i,label in [(2,'Temporal'),(3,'Moderate')]:
    lines.append(r'\nextgroupplot[title={'+label+'}]')
    for m,style in [('MO-MSA','tealmark,mark=*'),('Adj','inkblue,dashed,mark=square*'),('SetCross','orange!85!black,dotted,mark=triangle*')]:
        jobs=[json.loads(p.read_text())['methods'][m] for p in sorted((root/'experiment/final_cpu/results/component30/jobs'/ds[i]).glob('*.json'))]
        assert len(jobs)==30
        y=[sum(max([v[0] for s,v in zip(j['sets'],j['scores']) if len(s)<=k] or [0]) for j in jobs)/30 for k in range(1,21)]
        print(label,m,y[9],y[-1])
        lines.append(r'\addplot[thick,mark size=1.3pt,'+style+'] coordinates {'+' '.join(f'({k},{v:.5f})' for k,v in enumerate(y,1))+'};')
(out/'component_reach.tex').write_text('\n'.join(lines),encoding='utf8')
