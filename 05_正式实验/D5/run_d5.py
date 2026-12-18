"""Exploratory diagnostic of early clamp duration on E1's frozen graph pairs."""
import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

here = Path(__file__).resolve().parent
e1 = here.parent / "E1"
spec = json.loads((here/"protocol.json").read_text())
parser = argparse.ArgumentParser()
parser.add_argument("--out", default="outputs")
out = (here/parser.parse_args().out).resolve()
if out.parent != here:
    raise ValueError("out must be a D5 subfolder")
out.mkdir(exist_ok=False)
(out/"assignments").mkdir()
stream = (out/"run.log").open("x")


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def log(text):
    msg = datetime.now().astimezone().isoformat()+" "+text
    print(msg, flush=True)
    print(msg, file=stream, flush=True)


log("D5 post hoc, original E1 pairs only, frozen protocol "+sha(here/"protocol.json"))
if sha(e1/"run_e1.py") != spec["run_sha256"] or sha(e1/"protocol.json") != spec["protocol_sha256"]:
    raise ValueError("E1 files changed")
sys.path.insert(0, str(e1))
import run_e1 as e

weights = e.SRC/"model/SeedGNN-model.pth"
files = [e1/"outputs"/f"graph_{g:02d}.npz" for g in range(20)]
info = dict(python=sys.version, torch=torch.__version__, numpy=np.__version__, scipy=e.version("scipy"),
            command=" ".join([".venv/bin/python -I -B -u 05_正式实验/D5/run_d5.py",*sys.argv[1:]]),
            run=sha(Path(__file__)), protocol=sha(here/"protocol.json"), weights=sha(weights),
            inputs={f.name:sha(f) for f in files})
(out/"manifest.json").write_text(json.dumps(info,ensure_ascii=False,indent=2)+"\n")
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
torch.manual_seed(0)
model = e.SeedGNN(6,4)
model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True),strict=True)
model.eval().requires_grad_(False)
all_on = np.ones(40,dtype=bool)
labels = spec["methods"]
idx = [e.CONDS.index(c) for c in spec["conditions"]]
counts = np.zeros((20,3,len(labels),3),dtype=np.int64)
with torch.inference_mode():
    for g,f in enumerate(files):
        with np.load(f,allow_pickle=False) as z:
            a,b = [torch.from_numpy(z[k]).float() for k in ("A1","A2")]
            src, truth = z["seed_src"],z["truth"]
            targets = z["seed_dst"][idx]
            e_pred = z["pred"][idx]
            support = z["support"][idx]
        pred = np.empty((3,len(labels),6,500),dtype=np.int16)
        for c,dst in enumerate(targets):
            valid = truth[src] == dst
            e.require(valid.sum()==(40 if c==0 else 32),"wrong input count")
            for j,m in enumerate(labels):
                if m in spec["reuse"]:
                    history = e_pred[c,e.METHODS.index(m)]
                else:
                    if m == "known_correct":
                        masks = [all_on]*2+[valid]*4
                    else:
                        k=int(m[1:])
                        masks = [all_on]*k+[~all_on]*(6-k)
                    _,history=e.staged(model,a,b,torch.from_numpy(src),torch.from_numpy(dst),masks)
                pred[c,j]=history
                hit=history[-1]==truth
                counts[g,c,j]=[hit.sum(),(~hit[src]&valid).sum(),(hit[src]&~valid).sum()]
        e.require(np.array_equal(pred[0,6],pred[0,8]),"clean known-correct must equal k6")
        np.savez_compressed(out/"assignments"/f.name,pred=pred,truth=truth,seed_src=src,
                            seed_dst=targets,support=support)
        if (g+1)%5==0:
            log(f"processed {g+1}/20 graph pairs")
log("method,clean_pct,mixed20_pct,mixed20_harmed,mixed20_recovered")
for j,m in enumerate(labels):
    acc,harm,rec = counts[:,1:,j].mean(axis=(0,1))
    log(f"{m},{counts[:,0,j,0].mean()/5:.3f},{acc/5:.3f},{harm:.3f},{rec:.3f}")
log("Completed. Reused 240 E1 results, evaluated 300 new policies. Independent units: 20 pairs.")
stream.close()
