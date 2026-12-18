"""Bootstrap the graph-pair differences after averaging over noise and partitions."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

HOME = Path(__file__).resolve().parent
CFG = json.loads((HOME / "protocol.json").read_text())
parser = argparse.ArgumentParser()
parser.add_argument("--out", default="outputs")
OUT = (HOME/parser.parse_args().out).resolve()
if OUT.parent != HOME:
    raise ValueError("out path")
with (OUT / "per_pair.csv").open() as f:
    rows = list(csv.DictReader(f))
d = {(int(r["repeat"]), int(r["graph_id"]), r["method"], r["condition"]):r for r in rows}
if len(d) != 800 or len(rows) != 800:
    raise ValueError("incomplete records")
indices = np.random.default_rng(CFG["bootstrap_seed"]).integers(0,20,size=(CFG["bootstrap_draws"],20))


def write(name, records):
    with (OUT/name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def paired(values):
    lo, hi = np.percentile(values[indices].mean(axis=1), [2.5,97.5])
    return dict(diff_pp=round(float(values.mean()),9), ci_low=round(float(lo),9),
                ci_high=round(float(hi),9), wins=int(sum(values>0)), ties=int(sum(values==0)),
                losses=int(sum(values<0)))


def matrix(m, field):
    # Shape: repetitions x graph pairs x noise types.
    return np.array([[[int(d[r,g,m,c][field]) for c in ("cycle","external")]
                      for g in range(20)] for r in range(5)])


def per_graph(values, r):
    within = values.mean(axis=2)
    return within.mean(axis=0) if r == "all" else within[r]


methods, contrasts, graph_rows = [], [], []
for rep in [0,1,2,3,4,"all"]:
    all_stats = {}
    for m in CFG["methods"]:
        stats = {k:per_graph(matrix(m,k),rep) for k in ("correct","harmed","recovered","other_correct")}
        all_stats[m] = stats
        methods.append(dict(repeat=rep,method=m,n_graphs=20,accuracy_pct=round(stats["correct"].mean()/5,9),
                            harmed_mean=round(stats["harmed"].mean(),9),
                            recovered_mean=round(stats["recovered"].mean(),9),
                            other_correct_mean=round(stats["other_correct"].mean(),9)))
        for g in range(20):
            graph_rows.append(dict(repeat=rep,method=m,graph_id=g,**{k:v[g] for k,v in stats.items()}))
    for m in ("k6","k2","random"):
        deltas = {k:(all_stats["select"][k] - all_stats[m][k]).round(10) for k in all_stats[m]}
        contrasts.append(dict(repeat=rep,contrast="select-"+m,n_graphs=20,
                              **paired(deltas["correct"]/5),
                              harmed_delta=round(deltas["harmed"].mean(),9),
                              recovered_delta=round(deltas["recovered"].mean(),9),
                              other_correct_delta=round(deltas["other_correct"].mean(),9)))
write("methods.csv",methods)
write("contrasts.csv",contrasts)
write("graph_means.csv",graph_rows)
print((OUT/"methods.csv").read_text())
print((OUT/"contrasts.csv").read_text())
