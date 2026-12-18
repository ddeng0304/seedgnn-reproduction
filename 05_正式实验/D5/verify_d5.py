"""Read-only audit of D5. Recompute all counts and intervals from discrete assignments."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


here=Path(__file__).resolve().parent
e1=here.parent/"E1"
p=argparse.ArgumentParser()
p.add_argument("--out",default="outputs")
out=here/p.parse_args().out
manifest=json.loads((out/"manifest.json").read_text())
spec=json.loads((here/"protocol.json").read_text())
ms=["k0","k1","k2","k3","k4","k5","k6","select","known_correct"]
cs=["clean","cycle","external","mixed20"]


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def check(value,msg):
    if not value:
        raise ValueError(msg)


def load(path,keys,n):
    with path.open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    d={tuple(v[k] for k in keys.split()):v for v in rows}
    check(len(rows)==len(d)==n,path)
    return d


def compare(row,**kw):
    for k,value in kw.items():
        if value=="":
            check(row[k]=="",(k,row))
        else:
            check(abs(float(row[k])-value)<1e-8,(k,value,row))


check(spec["methods"]==ms and spec["conditions"]==[["clean",0],["cycle",20],["external",20]],"design")
check(sha(e1/"run_e1.py")==spec["run_sha256"] and sha(e1/"protocol.json")==spec["protocol_sha256"],"E1 code")
check(sha(here/"run_d5.py")==manifest["run"] and sha(here/"protocol.json")==manifest["protocol"],"D5 code")
check(manifest["weights"]==json.loads((e1/"outputs"/"manifest.json").read_text())["weights_sha256"],"weights")
raw=load(out/"per_pair.csv","graph_id condition method",720)
agg=load(out/"summary.csv","condition method",36)
comp=load(out/"contrasts.csv","condition contrast",64)
# Keep the two-condition sums as integers until the final division.
mat=np.zeros((20,4,9,4),dtype=np.int64)
for g in range(20):
    name=f"graph_{g:02d}.npz"
    path=e1/"outputs"/name
    check(sha(path)==manifest["inputs"][name],"changed E1 graph")
    with np.load(path,allow_pickle=False) as old, np.load(out/"assignments"/name,allow_pickle=False) as z:
        src,truth=old["seed_src"],old["truth"]
        check(np.array_equal(z["truth"],truth) and np.array_equal(z["seed_src"],src),"truth")
        pred=z["pred"]
        check(pred.shape==(3,9,6,500) and np.all(np.sort(pred,axis=-1)==np.arange(500)),"permutation")
        for i,idx in enumerate([0,2,6]):
            dst=old["seed_dst"][idx]
            check(np.array_equal(dst,z["seed_dst"][i]) and np.array_equal(old["support"][idx],z["support"][i]),"inputs")
            valid=dst==truth[src]
            check(valid.sum()==(40 if i==0 else 32),"wrong targets")
            for j,b in [(0,1),(2,2),(6,0),(7,4)]:
                check(np.array_equal(pred[i,j],old["pred"][idx,b]),f"E1 parity {g} {i} {j}")
            for j,m in enumerate(ms):
                y=pred[i,j]
                k=j if j<7 else 2
                check(np.array_equal(y[:k],pred[i,6,:k]),"clamped prefix changed")
                if j>=7:
                    keep=old["support"][idx] if j==7 else valid
                    check(np.all(y[2:,src[keep]]==dst[keep]),"fixed pair lost")
                solved=np.flatnonzero(y[-1]==truth)
                lost=np.setdiff1d(src[valid],solved).size
                fixed=np.intersect1d(src[~valid],solved).size
                other=np.setdiff1d(solved,src).size
                check(solved.size==valid.sum()-lost+fixed+other,"decomposition")
                mat[g,i,j]=[solved.size,lost,fixed,other]
        check(np.array_equal(pred[0,6],pred[0,8]),"clean diagnostic")
        mat[g,3]=mat[g,1]+mat[g,2]
print("PASS: 20 original pairs, 540 histories, 3240 permutations, 240 E1 copies, prefix and clamp checks.")
draw=np.random.default_rng(600000).integers(20,size=(10000,20))
for i,c in enumerate(cs):
    scale=2 if i==3 else 1
    n=40 if i==0 else 32
    for j,m in enumerate(ms):
        v=mat[:,i,j]
        for g in range(20):
            total,harm,rec,other=v[g]/scale
            compare(raw[str(g),c,m],correct=total,harmed=harm,recovered=rec,other_correct=other,
                    accuracy_pct=total/5,retention_pct=100*(n-harm)/n,
                    recovery_pct=100*rec/8 if i else "",other_pct=100*other/460)
        a,h,r,o=v.sum(axis=0)/(20*scale)
        lo,hi=np.quantile(v[:,0][draw].sum(axis=1),[.025,.975])/(20*scale*5)
        compare(agg[c,m],n_graphs=20,accuracy_pct=a/5,ci_low=lo,ci_high=hi,harmed_mean=h,
                recovered_mean=r,other_correct_mean=o,retention_pct=(n-h)*100/n,
                recovery_pct=r*100/8 if i else "",other_pct=o*100/460)
        for k in [7,2]:
            if k==j:
                continue
            diff=mat[:,i,k]-v
            dt,dh,dr,do=diff.sum(axis=0)/(20*scale)
            vals=diff[:,0]
            lo,hi=np.quantile(vals[draw].sum(axis=1),[.025,.975])/(20*scale*5)
            compare(comp[c,ms[k]+"-"+m],n_graphs=20,diff_pp=dt/5,ci_low=lo,ci_high=hi,
                    harmed_delta=dh,recovered_delta=dr,other_correct_delta=do,
                    wins=sum(vals>0),ties=sum(vals==0),losses=sum(vals<0))
print("PASS: 540 per-condition rows and 180 within-pair means, 36 summaries, 64 paired contrasts and intervals.")
