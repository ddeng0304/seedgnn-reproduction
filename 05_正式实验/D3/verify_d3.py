"""Read-only audit. Reconstruct all counts, contrasts and intervals from saved assignments."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
E = HERE.parent/"E1"
parser=argparse.ArgumentParser()
parser.add_argument("--out",default="outputs")
OUT=HERE/parser.parse_args().out


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def check(ok,why):
    if not ok:
        raise ValueError(why)


def table(name,fields,size):
    with (OUT/name).open() as f:
        rows=list(csv.DictReader(f))
    d={tuple(row[x] for x in fields.split()):row for row in rows}
    check(len(rows)==len(d)==size,name)
    return d


def compare(row,**values):
    for field,value in values.items():
        check(abs(float(row[field])-float(value))<1e-8,(field,value,row))


M=["k6","k2","random","select"]
C=["cycle","external"]
meta=json.loads((OUT/"manifest.json").read_text())
cfg=json.loads((HERE/"protocol.json").read_text())
check(meta["run_sha256"]==sha(HERE/"run_d3.py") and
      meta["protocol_sha256"]==sha(HERE/"protocol.json"),"runner or config changed")
check(cfg["E1_run_sha256"]==sha(E/"run_e1.py") and
      cfg["E1_protocol_sha256"]==sha(E/"protocol.json"),"E1 changed")
rows=table("per_pair.csv","repeat graph_id condition method",800)
stats=table("methods.csv","repeat method",24)
contrasts=table("contrasts.csv","repeat contrast",18)
means=table("graph_means.csv","repeat method graph_id",480)
all_counts=np.empty((5,20,2,4,4),dtype=np.int64)
for g in range(20):
    src=E/"outputs"/f"graph_{g:02d}.npz"
    check(sha(src)==meta["inputs"][src.name],"graph changed")
    with np.load(src,allow_pickle=False) as zz:
        ids,truth=zz["seed_src"],zz["truth"]
        supplied=zz["seed_dst"][[2,6]]
        orig=zz["pred"][[2,6]][:,[0,2,3,4]]
        pre={k:zz[k][[2,6]] for k in ("support","random_keep","fold_pred")}
        pre["fold"]=zz["fold"]
    other=np.setdiff1d(np.arange(500),ids)
    for r in range(5):
        seed=(900000+100*(r-1)+g if r else 400000+g)
        rand=(910000+100*(r-1)+g if r else 500000+g)
        with np.load(OUT/"evidence"/f"r{r}_g{g:02d}.npz",allow_pickle=False) as z:
            check(np.array_equal(z["truth"],truth) and np.array_equal(z["seed_src"],ids)
                  and np.array_equal(z["supplied"],supplied),"input changed")
            fold,order,all_pred=z["fold"],z["order"],z["pred"]
            check(np.array_equal(fold,np.random.default_rng(seed).permutation(40)%10)
                  and np.array_equal(order,np.random.default_rng(rand).permutation(40)),"RNG")
            check(np.array_equal(orig[:,:2],all_pred[:,:2]),"fixed baselines")
            if not r:
                check(np.array_equal(orig,all_pred) and all(np.array_equal(z[k],v) for k,v in pre.items()),"E1 parity")
            check(np.all(np.sort(all_pred,axis=-1)==np.arange(500)) and
                  np.all(np.sort(z["fold_pred"],axis=-1)==np.arange(500)),"permutation")
            for i,kind in enumerate(C):
                dst=supplied[i]
                known=dst==truth[ids]
                check(known.sum()==32,"wrong noise")
                held=z["fold_pred"][i]
                for f in range(10):
                    keep=fold!=f
                    check(np.all(held[f,ids[keep]]==dst[keep]),"36 retained inputs")
                selected=held[fold,ids]==dst
                random=np.isin(np.arange(40),order[:selected.sum()])
                check(np.array_equal(selected,z["support"][i]) and np.array_equal(random,z["random_keep"][i]),"support")
                masks=[np.ones(40,dtype=bool),np.zeros(40,dtype=bool),random,selected]
                for j,m in enumerate(M):
                    row=rows[str(r),str(g),kind,m]
                    preds=all_pred[i,j]
                    keep=masks[j]
                    check(np.all(preds[:2]==orig[i,0,:2]) and
                          np.all(preds[2:,ids[keep]]==dst[keep]),"clamp or prefix changed")
                    hit=preds[-1]==truth
                    total=hit.sum()
                    harm=(~hit[ids[known]]).sum()
                    recovered=hit[ids[~known]].sum()
                    outside=hit[other].sum()
                    check(total==outside+32-harm+recovered,"count decomposition")
                    all_counts[r,g,i,j]=[total,harm,recovered,outside]
                    compare(row,correct=total,accuracy_pct=total/5,harmed=harm,recovered=recovered,
                            other_correct=outside,supported=selected.sum(),fold_seed=seed,random_seed=rand,error_pct=20)
                    check(row["source"]==("E1" if not r or j<2 else "D3"),"provenance")
print("PASS: 20 original graph pairs, 100 partition records, 2000 held-out assignments, 800 method rows.")
# Combine integer counts exactly before dividing: noise types x repeats per graph.
draws=np.random.default_rng(600000).integers(20,size=(10000,20))
for key in ["0","1","2","3","4","all"]:
    window=all_counts if key=="all" else all_counts[[int(key)]]
    den=2*len(window)
    sums=window.sum(axis=(0,2))
    for j,m in enumerate(M):
        for g in range(20):
            correct,harm,rec,other=sums[g,j]/den
            compare(means[key,m,str(g)],correct=correct,harmed=harm,recovered=rec,other_correct=other)
        t,h,r,o=sums[:,j].sum(axis=0)/(20*den)
        compare(stats[key,m],accuracy_pct=t/5,harmed_mean=h,recovered_mean=r,other_correct_mean=o,n_graphs=20)
        if m=="select":
            continue
        dif=sums[:,3]-sums[:,j]
        paired=dif[:,0]
        ci=np.quantile(paired[draws].sum(axis=1),[.025,.975])/(20*den*5)
        dt,dh,dr,do=dif.sum(axis=0)/(20*den)
        compare(contrasts[key,"select-"+m],diff_pp=dt/5,ci_low=ci[0],ci_high=ci[1],
                harmed_delta=dh,recovered_delta=dr,other_correct_delta=do,
                wins=(paired>0).sum(),ties=(paired==0).sum(),losses=(paired<0).sum(),n_graphs=20)
print("PASS: 480 graph summaries, 24 method summaries and 18 paired comparisons, including all bootstrap intervals.")
