"""E1: held-out validation of supplied matches and staged clamping (CPU only)."""
from pathlib import Path
from datetime import datetime
from time import perf_counter
import csv
import hashlib
import json
import platform
import sys
import os
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from importlib.metadata import version

HOME = Path(__file__).resolve().parent
ROOT = HOME.parents[1]
SRC = ROOT / "01_选题依据" / "SeedGNN_作者材料_721fb7b"
OUT = HOME / "outputs"
CFG = json.loads((HOME / "protocol.json").read_text())
N, M, F = CFG["n"], CFG["initial_count"], CFG["fold_count"]
CONDS, METHODS = CFG["conditions"], CFG["methods"]
assert (N, M, F, CFG["release_after"], CFG["layers"]) == (500,40,10,2,6)
assert METHODS == ["k6","k0","k2","random","select"]


def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def require(test, note):
    if not test:
        raise ValueError(note)


for filename,expected in {
    "GMAlgorithms.py": "0dea876fb16dfba00d72762d0149a5183a68860897a92d777e35cab9f21abb01",
    "SeedGNN.py": "2afac61f4f6b167b6ae525d7e95fbffe276d940804810696b8906d85ecd9c2d3",
    "model/SeedGNN-model.pth": "d097da82b92eeac1c72039eda10b6e973b30844e1ed75168117eabaefd891328",
}.items():
    require(sha(SRC/filename)==expected, "Bad author file: "+filename)
sys.path.insert(0,str(SRC))
from GMAlgorithms import SynGraph
from SeedGNN import SeedGNN, masked_softmax

def assign(scores):
    rows,cols=linear_sum_assignment(-scores.numpy())
    require(np.array_equal(rows,np.arange(N)), "Incomplete assignment")
    return cols


def staged(model, a, b, source, dest, hold):
    # Follow the released main class exactly, except the set of clamped pairs.
    # This function never receives ground truth, error locations or the error rate.
    seeds = torch.zeros((N,N))
    seeds[source,dest] = 1
    S = seeds.unsqueeze(-1)
    assignments, layers = [], []
    for layer,keep in enumerate(hold):
        H = torch.einsum("abh,bc->ach",torch.einsum("ij,jkh->ikh",a,S),b)
        if layer < model.num_layers-1:
            X = model.mlp[layer](H)/1000
        Y = masked_softmax(model.readout[layer](H).squeeze(-1))
        i,j = source[keep],dest[keep]
        Y[i,:] = 0
        Y[:,j] = 0
        Y[i,j] = 1
        col = assign(Y)
        layers.append(Y)
        assignments.append(col)
        if layer < model.num_layers-1:
            boost=torch.zeros_like(Y)
            boost[torch.arange(N),col]=10
            S=torch.cat([X,(Y*boost).unsqueeze(-1)],dim=2)
    return layers, np.array(assignments)


def held_out(net,a,b,src,dst,fold):
    per_fold = np.empty((F,N),dtype=np.int64)
    for f in range(F):
        used=fold!=f
        final,_=net(a,b,[src[used],dst[used]])
        per_fold[f]=assign(final)
    return per_fold, per_fold[fold,src.numpy()]==dst.numpy()


def time_now():
    return datetime.now().astimezone().isoformat()


def one_case(net,g):
    rngseed=CFG["graph_seed_base"]+g
    torch.manual_seed(rngseed)
    a,b,src_dst,ground=SynGraph(N,CFG["p"],CFG["s"],CFG["theta"])
    src,clean=src_dst
    ids=src.numpy()
    truth=ground.numpy()
    noisy_rng=np.random.default_rng(CFG["noise_seed_base"]+g)
    order=noisy_rng.permutation(M)
    outsiders=noisy_rng.permutation(np.setdiff1d(np.arange(N), clean.numpy()))
    fold=np.random.default_rng(CFG["fold_seed_base"]+g).permutation(M)%F
    control_order=np.random.default_rng(CFG["random_keep_seed_base"]+g).permutation(M)
    isseed=np.isin(np.arange(N),ids)
    all_ids=np.ones(M,dtype=bool)
    none=~all_ids
    ranks=np.argsort(control_order)
    arrays={key:[] for key in ("seed_dst","fold_pred","support","random_keep","pred")}
    records=[]
    for kind,pct in CONDS:
        m=M*pct//100
        target=clean.numpy().copy()
        picked=order[:m]
        if kind=="cycle":
            target[picked]=np.roll(target[picked],1)
        elif kind=="external":
            target[picked]=outsiders[:m]
        valid=(target==truth[ids])
        require(np.unique(target).size==M and np.sum(~valid)==m, "wrong noise")
        dst=torch.from_numpy(target)
        start=perf_counter()
        fold_pred,support=held_out(net,a,b,src,dst,fold)
        pre_s=perf_counter()-start
        random_keep=ranks<int(support.sum())
        policies={"k6":[all_ids]*6, "k0":[none]*6,"k2":[all_ids]*2+[none]*4,
                  "random":[all_ids]*2+[random_keep]*4,"select":[all_ids]*2+[support]*4}
        all_preds=[]
        for method in METHODS:
            start=perf_counter()
            mats,history=staged(net,a,b,src,dst,policies[method])
            main_s=perf_counter()-start
            if method=="k6":
                _,ref=net(a,b,[src,dst])
                require(len(ref)==6 and all(torch.equal(r,x) for r,x in zip(ref,mats)),
                        "k6 differs from original author forward")
            matched=history[-1]==truth
            seed_hit=matched[ids]
            recovered=int(seed_hit[~valid].sum())
            retained=int(seed_hit[valid].sum())
            other=int(matched[~isseed].sum())
            require(other+recovered+retained==int(matched.sum()), "score mismatch")
            records.append(dict(graph_id=g,rng_seed=rngseed,condition=kind,error_pct=pct,
                method=method,wrong=m,correct=int(matched.sum()),other_correct=other,
                recovered=recovered,retained=retained,supported=int(support.sum()),
                wrong_supported=int(support[~valid].sum()),good_supported=int(support[valid].sum()),
                fixed_after_two=int(policies[method][2].sum()),accuracy=float(matched.mean()),
                other_accuracy=other/(N-M),recovery_rate=recovered/m if m else "",
                retention_rate=retained/(M-m),forward_s=main_s,
                support_s=pre_s if method=="select" else 0.0,
                total_s=main_s+(pre_s if method=="select" else 0.0)))
            all_preds.append(history)
        for key,val in zip(arrays,(target,fold_pred,support,random_keep,np.array(all_preds))):
            arrays[key].append(val)
    target_file=OUT/f"graph_{g:02d}.npz"
    temp=OUT/f"graph_{g:02d}.tmp.npz"
    np.savez_compressed(temp,A1=a.numpy().astype(np.uint8),A2=b.numpy().astype(np.uint8),
                        truth=truth,seed_src=ids,fold=fold,**arrays)
    temp.replace(target_file)
    return records


def main():
    require(sys.flags.optimize==0,"Assertions must be enabled")
    OUT.mkdir(exist_ok=True)
    require(not (OUT/"manifest.json").exists(),"Output directory already started, preserve it")
    torch.set_num_threads(CFG["threads"])
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    net=SeedGNN(CFG["layers"],CFG["hid"])
    weights=SRC/"model/SeedGNN-model.pth"
    net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True),strict=True)
    net.requires_grad_(False)
    net.eval()
    manifest=dict(started=time_now(),run_script_sha256=sha(__file__),
                  protocol_sha256=sha(HOME/"protocol.json"),weights_sha256=sha(weights),
                  python=platform.python_version(),platform=platform.platform(),
                  packages={k:version(k) for k in ("torch","torch-geometric","numpy","scipy")},
                  command=".venv/bin/python -I -B -u 05_正式实验/E1/run_e1.py")
    print(json.dumps(manifest,indent=2,ensure_ascii=False))
    (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+"\n")
    low,high=CFG["graph_ids"]
    with torch.inference_mode(), (OUT/"per_pair.csv").open("x",newline="") as fp:
        for g in range(low,high+1):
            t=perf_counter()
            records=one_case(net,g)
            if g==low:
                writer=csv.DictWriter(fp,fieldnames=list(records[0]))
                writer.writeheader()
            writer.writerows(records)
            fp.flush()
            print(f"{time_now()}  graph {g:02d}  rows={len(records)}  original parity=9/9  {perf_counter()-t:.3f}s",flush=True)
    print("FINISHED", time_now())


if __name__=="__main__":
    main()
