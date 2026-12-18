"""Compute D5 diagnostic summaries and paired percentile intervals from saved assignments."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

root=Path(__file__).resolve().parent
cfg=json.loads((root/"protocol.json").read_text())
p=argparse.ArgumentParser()
p.add_argument("--out",default="outputs")
out=(root/p.parse_args().out).resolve()
if out.parent!=root:
    raise ValueError("out path")
methods=cfg["methods"]
conditions=["clean","cycle","external","mixed20"]
draw=np.random.default_rng(cfg["bootstrap_seed"]).integers(0,20,size=(cfg["draws"],20))


def write(name,rows):
    with (out/name).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def ci(values):
    lo,hi=np.percentile(values[draw].mean(axis=1),[2.5,97.5])
    return dict(ci_low=round(float(lo),9),ci_high=round(float(hi),9))


# Shape graphs x conditions x methods x metrics.
data=np.zeros((20,3,len(methods),4),dtype=np.int64)
for g in range(20):
    with np.load(out/"assignments"/f"graph_{g:02d}.npz",allow_pickle=False) as z:
        truth=z["truth"]
        src=z["seed_src"]
        originally_correct=z["seed_dst"]==truth[src]
        final=z["pred"][:,:,-1]
        initial=np.zeros(500,dtype=bool)
        initial[src]=True
        hit=final==truth
        data[g,:,:,0]=hit.sum(axis=-1)
        data[g,:,:,1]=((~hit[:,:,src]) & originally_correct[:,None,:]).sum(axis=-1)
        data[g,:,:,2]=(hit[:,:,src] & (~originally_correct[:,None,:])).sum(axis=-1)
        data[g,:,:,3]=hit[:,:,~initial].sum(axis=-1)
per_pair,summary,deltas=[],[],[]
for i,cond in enumerate(conditions):
    block=data[:,i] if i<3 else data[:,1:].mean(axis=1)
    for j,m in enumerate(methods):
        v=block[:,j]
        good=40 if i==0 else 32
        for g,(total,harm,rec,other) in enumerate(v):
            per_pair.append(dict(graph_id=g,condition=cond,method=m,
                source=("equal_mix" if i==3 else ("E1" if m in cfg["reuse"] else "D5")),
                correct=total,harmed=harm,recovered=rec,other_correct=other,
                accuracy_pct=total/5,retention_pct=(good-harm)*100/good,
                recovery_pct=rec*100/8 if i else "",other_pct=other*100/460))
        a,h,r,b=v.mean(axis=0)
        summary.append(dict(condition=cond,method=m,n_graphs=20,accuracy_pct=round(a/5,9),
             **ci(v[:,0]/5),harmed_mean=h,recovered_mean=r,other_correct_mean=b,
             retention_pct=round((good-h)*100/good,9),recovery_pct=round(r*100/8,9) if i else "",
             other_pct=round(b*100/460,9)))
        for base in ("select","k2"):
            if m==base:
                continue
            d=block[:,methods.index(base)]-v
            diff=d[:,0]/5
            da,dh,dr,db=d.mean(axis=0)
            deltas.append(dict(condition=cond,contrast=base+"-"+m,n_graphs=20,
                         diff_pp=round(da/5,9),**ci(diff),harmed_delta=dh,recovered_delta=dr,
                         other_correct_delta=db,wins=sum(diff>0),ties=sum(diff==0),losses=sum(diff<0)))
write("per_pair.csv",per_pair)
write("summary.csv",summary)
write("contrasts.csv",deltas)
print("D5 exploratory, existing 20 pairs. mixed20 is a within-graph mean, not an extra condition.")
for filename in ("summary.csv","contrasts.csv"):
    lines=(out/filename).read_text().splitlines()
    print(lines[0])
    print("\n".join(row for row in lines if row.startswith("mixed20,")))
