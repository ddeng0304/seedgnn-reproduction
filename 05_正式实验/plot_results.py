"""Build the three manuscript figures from the formal (not P0) tables."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

here=Path(__file__).resolve().parent
out=here/'图表'
out.mkdir(exist_ok=True)
available={f.name for f in font_manager.fontManager.ttflist}
font=next(n for n in ['Hiragino Sans GB','Noto Sans CJK SC','Microsoft YaHei','SimHei','Arial Unicode MS'] if n in available)
ink,gray,teal,rust='#142f42','#5b6876','#006c68','#ab451c'
plt.rcParams.update({'font.family':font,'font.size':11,'axes.unicode_minus':False,
    'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#96a1a6',
    'axes.labelcolor':ink,'text.color':ink,'xtick.color':ink,'ytick.color':ink,
    'xtick.major.size':3,'ytick.major.size':0,'lines.linewidth':2,'legend.frameon':False})
def rows(fn):
    with (here/fn).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def save(fig,name):
    fig.savefig(out/(name+'.png'),dpi=300,facecolor='white')
    plt.close(fig)
def grid(ax):
    ax.grid(axis='y',color='#d5dfe2',lw=.7)
    ax.set_axisbelow(True)
    ax.spines['left'].set_visible(False)
r1=rows('R1/results/summary.csv')
fig,axs=plt.subplots(1,2,figsize=(9.2,4.1),sharey=True)
fig.subplots_adjust(left=.089,right=.98,top=.871,bottom=.192,wspace=.1)
for i,(name,title) in enumerate([('seedgnn','A    SeedGNN'),('hop2','B    2-hop')]):
    ax=axs[i]
    grid(ax)
    table=[r for r in r1 if r['method']==name]
    get=lambda k:np.array([float(r[k]) for r in table])
    x=get('theta_pct')
    ax.plot(x,get('reference_pct'),ls='--',marker='s',ms=4,mfc='white',color=gray,lw=1.6,label='作者 README')
    ax.errorbar(x,get('mean_accuracy')*100,yerr=get('std_accuracy')*100,fmt='-o',color=teal,ms=4.8,
                capsize=2.8,elinewidth=1.2,label='实测均值 ± 标准差')
    ax.set(ylim=(-2,104),xlim=(-.5,20.5),xticks=x,yticks=np.arange(0,101,20),xlabel='初始对应占比（%）')
    ax.set_title(title,loc='left',fontsize=13,pad=7)
    ax.legend(loc='lower right',fontsize=9.5,handlelength=2.3)
axs[0].set_ylabel('全体匹配准确率（%）')
save(fig,'图1_稀疏图部分复现')
e1=rows('E1/outputs/summary.csv')
fig,axs=plt.subplots(1,2,figsize=(9.2,3.65),sharey=True)
fig.subplots_adjust(left=.09,right=.98,top=.849,bottom=.21,wspace=.1)
for i,(kind,title) in enumerate([('cycle','A    初始目标之间循环错位'),('external','B    换入集合外的目标')]):
    ax=axs[i]
    grid(ax)
    tab=[r for r in e1 if r['method']=='select' and r['condition'] in ('clean',kind)]
    get=lambda k:np.array([float(r[k]) for r in tab])
    x,y=get('error_pct'),get('diff_pp')
    ax.axhline(0,color=ink,ls='--',lw=1)
    ax.errorbar(x,y,yerr=[y-get('ci_low'),get('ci_high')-y],fmt='-o',color=teal,ms=5,capsize=4,elinewidth=1.35)
    ax.plot(x[2],y[2],marker='D',color=rust,mec='white',ms=8,zorder=6)
    ax.text(x[2]+1.4,y[2]+(1.04 if not i else -.93),f'{y[2]:+.2f}',color=rust,va='center')
    ax.set(ylim=(-2,6.4),xlim=(-3,43),xticks=x,yticks=np.arange(-2,7,2),xlabel='初始对应错误率（%）')
    ax.set_title(title,loc='left',fontsize=12,pad=8)
axs[0].set_ylabel('较全程固定的变化（百分点）')
save(fig,'图2_两种错配的净影响')
pg=rows('E1/outputs/primary_per_graph.csv')
stats=json.loads((here/'E1/outputs/primary.json').read_text())['primary_select_minus_k6']
v=np.array([float(r['select_avg_diff_pp']) for r in pg])
x=np.arange(20)
assert np.array_equal(x,[int(r['graph_id']) for r in pg]) and np.isclose(v.mean(),stats['diff_pp'])
fig,ax=plt.subplots(figsize=(9.2,3.25))
fig.subplots_adjust(left=.086,right=.985,top=.97,bottom=.246)
grid(ax)
ax.axhline(0,color=gray,lw=1)
ax.bar(x,v,width=.65,color=np.where(v>0,teal,rust))
ax.axhline(v.mean(),color=ink,ls='--',lw=1.4)
ax.text(.05,6.35,'虚线为均值 +%.3f'%v.mean(),color=ink)
ax.set(xlim=(-.75,19.75),ylim=(-1.33,7.45),xticks=x,yticks=[-1,0,2,4,6],
       xlabel='图对编号',ylabel='准确率差（百分点）')
save(fig,'图3_主比较逐图差值')
print("R1/E1 figures created from summary tables.")
