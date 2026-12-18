"""Derive descriptive statistics and the prespecified paired bootstrap from saved counts."""
from pathlib import Path
import csv
import json
import numpy as np

HOME = Path(__file__).resolve().parent
OUT = HOME / "outputs"
CONF = json.loads((HOME / "protocol.json").read_text())
COND, METHODS = CONF["conditions"], CONF["methods"]
D = {}
with (OUT/"per_pair.csv").open(encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        key = (r["condition"],int(r["error_pct"]),r["method"],int(r["graph_id"]))
        assert key not in D
        D[key] = r
assert len(D) == 900
G = 20
rng = np.random.default_rng(CONF["bootstrap_seed"])
indices = rng.integers(0,G,size=(CONF["bootstrap_draws"],G))


def write_csv(name, rows):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def vec(kind,pct,method,metric):
    return np.array([float(D[kind,pct,method,g][metric]) for g in range(G)])


def paired(x):
    lo,hi = np.percentile(x[indices].mean(axis=1), [2.5,97.5])
    return {"diff_pp":float(x.mean()),"sd_pp":float(x.std(ddof=1)),
            "ci_low":float(lo),"ci_high":float(hi),
            "wins":int((x>0).sum()),"ties":int((x==0).sum()),"losses":int((x<0).sum())}


summary, support_rows, deltas = [], [], {}
for kind,pct in COND:
    wrong=40*pct//100
    good=40-wrong
    base=vec(kind,pct,"k6","correct")
    for method in METHODS:
        get=lambda metric: vec(kind,pct,method,metric)
        num,other,rec,ret=map(get,("correct","other_correct","recovered","retained"))
        assert np.array_equal(num,other+rec+ret)
        diffs = (num - base)/5
        deltas[kind,pct,method] = diffs
        summary.append(dict(condition=kind,error_pct=pct,method=method,n_graphs=G,
            accuracy_pct=num.mean()/5,accuracy_sd_pct=num.std(ddof=1)/5,
            other_pct=other.mean()*100/460,recovered_mean=rec.mean(),
            recovery_pct=rec.mean()*100/wrong if wrong else "",
            lost_mean=good-ret.mean(),retention_pct=ret.mean()*100/good,
            outside_change_mean=(other-vec(kind,pct,"k6","other_correct")).mean(),
            mean_fixed=get("fixed_after_two").mean(),mean_time_ms=get("total_s").mean()*1000,
            **paired(diffs)))
    support_rows.append(dict(condition=kind,error_pct=pct,wrong=wrong,
        supported_mean=get("supported").mean(),supported_pct=get("supported").mean()*100/40,
        good_support_pct=get("good_supported").mean()*100/good,
        wrong_support_pct=get("wrong_supported").mean()*100/wrong if wrong else ""))
write_csv("summary.csv",summary)
write_csv("support.csv",support_rows)
# Average the two error constructions on the SAME graph before statistical analysis.
avg = {m:(deltas["cycle",20,m]+deltas["external",20,m])/2 for m in METHODS}
by_graph=[]
for g in range(G):
    row={"graph_id":g}
    for name in METHODS:
        for kind in ("cycle","external"):
            row[kind+"_"+name+"_diff_pp"]=deltas[kind,20,name][g]
        row[name+"_avg_diff_pp"]=avg[name][g]
    by_graph.append(row)
write_csv("primary_per_graph.csv",by_graph)
primary=paired(avg["select"])
aux={m:paired(avg["select"]-avg[m]) for m in ("k2","random","k0")}
out={"primary_select_minus_k6":primary,
     "select_minus_k6_by_noise":{k:paired(deltas[k,20,"select"]) for k in ("cycle","external")},
     "secondary_select_minus_control":aux,
     "clean_select_minus_k6":paired(deltas["clean",0,"select"]),
     "bootstrap_unit":"one independent graph pair, 20 units",
     "bootstrap_seed":CONF["bootstrap_seed"],"draws":CONF["bootstrap_draws"],
     "cost_mean_ms_among_180_conditions":{m:float(np.mean([r["mean_time_ms"] for r in summary
                                                              if r["method"]==m])) for m in METHODS}}
(OUT/"primary.json").write_text(json.dumps(out,indent=2,ensure_ascii=False)+"\n")
print(json.dumps(out,indent=2,ensure_ascii=False))
# Original illustrative case rule (lower median, then minimum for failure) on the approved primary measure.
order=np.lexsort((np.arange(G),avg["select"]))
case_ids=[("typical",int(order[9]))]
if avg["select"][order[0]]<0 and order[0]!=order[9]:
    case_ids.append(("worst",int(order[0])))
examples=[]
for role,g in case_ids:
    with np.load(OUT/f"graph_{g:02d}.npz",allow_pickle=False) as data:
        src,y = data["seed_src"],data["truth"]
        pred=data["pred"]
        for kind in ("cycle","external"):
            j=COND.index([kind,20])
            dst=data["seed_dst"][j]
            for i,u in enumerate(src):
                row=dict(role=role,graph_id=g,condition=kind,node=int(u),truth=int(y[u]),
                         supplied=int(dst[i]),originally_correct=int(y[u]==dst[i]),
                         supported=int(data["support"][j,i]),fold=int(data["fold"][i]))
                for m in ("k6","select"):
                    for layer,col in enumerate(pred[j,METHODS.index(m),:,u],1):
                        row[f"{m}_layer_{layer}"]=int(col)
                examples.append(row)
write_csv("case_details.csv",examples)
