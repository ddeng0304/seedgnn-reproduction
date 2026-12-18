"""Post-hoc diagnostics on all R1 pairs. No training or new random samples.
Reads the pinned author programs, R1 config, per_pair.csv and raw arrays.
Only writes two CSVs in the current script's directory.
"""
from pathlib import Path
import csv
import hashlib
import json
import sys

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
R1 = HERE.parent / 'R1'
OUT = R1 / 'results'
cfg = json.loads((R1/'config.json').read_text(encoding='utf-8'))
AUTH = HERE.parents[1] / cfg['author']['directory']
if not __debug__:
    raise RuntimeError('Please enable checks')
for name, sha in cfg['author']['sha256'].items():
    assert hashlib.sha256((AUTH/name).read_bytes()).hexdigest() == sha
sys.path.insert(0, str(AUTH))
from GMAlgorithms import SynGraph, MultiHop
from SeedGNN import SeedGNN

n, p, s = 500, .01, .8
q, r = p*s*s, p*s*(1-s)
idx = np.arange(n)
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
torch.manual_seed(0)
model = SeedGNN(num_layers=6, hid=4)
model.load_state_dict(torch.load(AUTH/'model/SeedGNN-model.pth',
                                 map_location='cpu',weights_only=True),strict=True)
model.eval().requires_grad_(False)
with (OUT/'per_pair.csv').open(encoding='utf-8',newline='') as f:
    data = {(row['graph_id'],row['method']): row for row in csv.DictReader(f)}
assert len(data) == 220


def write_csv(name, rows):
    with (HERE/name).open('w',encoding='utf-8-sig',newline='') as fp:
        w = csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def free_set(A,B,unseeded):
    # B is aligned by the true mapping only in this post-hoc audit.
    S = unseeded & ~(A & B).any(axis=1)
    # A target in B[S] shares a neighbor outside S with this source.
    avoid = (A[S][:,~S].astype(np.int32) @ B[S][:,~S].T > 0).any(axis=1)
    # Conservative rule: reject ALL sources with A-edges inside S.
    avoid |= A[S][:,S].any(axis=1)
    H = np.flatnonzero(S)[~avoid]
    # Any reassignment inside H creates zero common edges touching H.
    assert not A[H][:,S].any()
    assert not (A[H][:,~S].astype(np.int32) @ B[H][:,~S].T).any()
    return S,H


def audit_one(level,theta,it):
    pct = 2*level
    graph_id = f'R1_{pct:02d}_{it:02d}'
    folder = OUT/'pairs'/graph_id
    # As in TestER, use the torch scalar theta unchanged. Do not cast to Python float first.
    torch.manual_seed(100000+100*level+it)
    x,y,seed,truth = SynGraph(n,p,s,theta)
    assert len(seed[0]) == int(n*theta) == 5*pct
    with np.load(folder/'inputs.npz',allow_pickle=False) as d:
        for key,actual in zip(['A1','A2','seed_src','seed_dst','truth'],[x,y,*seed,truth]):
            assert np.array_equal(d[key],actual.numpy()),(graph_id,key)
    # Selected paths from TestER, not its unrelated baselines.
    with np.load(folder/'assignments.npz',allow_pickle=False) as m:
        pred1,pred2 = m['seedgnn'],m['hop2']
        last,hist = model(x,y,seed)
        assert len(hist)==6
        for j,matrix in enumerate(hist):
            rows,cols=linear_sum_assignment(-matrix.numpy())
            assert np.array_equal(rows,idx) and np.array_equal(cols,m['seedgnn_layers'][j])
        assert np.array_equal(cols,pred1)
        c1=int(model.acc(last,[torch.arange(n),truth]))
        B1,B2=((((torch.mm(a,a)>0).float()-a-torch.eye(n))>0).float() for a in (x,y))
        result=seed
        for j in range(3):
            result=MultiHop(B1,B2,result)
            assert np.array_equal(result[0].numpy(),idx)
            assert np.array_equal(result[1].numpy(),m['hop2_rounds'][j])
        assert np.array_equal(result[1].numpy(),pred2)
        c2=int(sum((result[1]==truth).float()))
    t=truth.numpy()
    assert np.array_equal(np.sort(t),idx)
    assert np.array_equal(t[seed[0].numpy()],seed[1].numpy())
    ok1,ok2=pred1==t,pred2==t
    assert c1==int(data[graph_id,'seedgnn']['correct'])==ok1.sum()
    assert c2==int(data[graph_id,'hop2']['correct'])==ok2.sum()
    A=x.numpy().astype(bool)
    B=y.numpy()[np.ix_(t,t)].astype(bool)
    C=A & B
    U=np.ones(n,dtype=bool)
    U[seed[0].numpy()]=False
    S,H=free_set(A,B,U)
    W=U & C[:,~U].any(axis=1)
    return dict(graph_id=graph_id,theta_pct=pct,tensor_theta=theta.item(),n_seeds=int(n*theta),
                degree1=A.sum()/n,degree2=B.sum()/n,shared_degree=C.sum()/n,
                isolated1=int((~A.any(1)).sum()),isolated2=int((~B.any(1)).sum()),
                no_shared=int(S.sum()),free_size=len(H),
                oracle_mean_bound_pct=100-max(0,len(H)-1)*100/n,
                seedgnn_hits=c1,hop2_hits=c2,
                no_shared_seedgnn_hits=int(ok1[S].sum()),no_shared_hop2_hits=int(ok2[S].sum()),
                witnessed=int(W.sum()),witnessed_seedgnn_hits=int(ok1[W].sum()),
                unwitnessed=int((U & ~W).sum()),unwitnessed_seedgnn_hits=int(ok1[U & ~W].sum()))


def report(rows):
    assert len(rows)==10
    theta_pct=rows[0]['theta_pct']
    u=n-rows[0]['n_seeds']
    isolated_mean=u*(1-q)**(n-1)
    h_lower=isolated_mean-u*(u-1)*(r*(1-q)**(2*n-4)+(n-2)*r*r*(1-q)**(2*n-5))
    summary=dict(theta_pct=theta_pct,n_seeds=n-u,theory_no_shared=isolated_mean,
                 theory_free_lower=h_lower,theory_mean_bound_pct=100-max(0,h_lower-1)*100/n)
    for name in ('degree1','degree2','shared_degree','isolated1','isolated2','no_shared',
                 'free_size','oracle_mean_bound_pct'):
        summary[name+'_mean']=sum(x[name] for x in rows)/len(rows)
    for name in list(rows[0])[list(rows[0]).index('seedgnn_hits'):]:
        summary[name+'_total']=sum(x[name] for x in rows)
    for method in ('seedgnn','hop2'):
        acc=[100*x[method+'_hits']/n for x in rows]
        summary[method+'_min_pct']=min(acc)
        summary[method+'_max_pct']=max(acc)
    return summary


def main():
    records,summary=[],[]
    print('CPU PyTorch',torch.__version__,'default dtype',torch.get_default_dtype())
    with torch.inference_mode():
        for k,theta in enumerate(torch.linspace(0,.2,steps=11)):
            group=[audit_one(k,theta,j) for j in range(10)]
            records.extend(group)
            summary.append(report(group))
            print(f'{2*k:2d}%   seeds={int(theta*n):3d}   checked={len(group)}')
    write_csv('per_pair.csv',records)
    write_csv('summary.csv',summary)
    print('PASS 110 inputs, 660 layer assignments, 330 2-hop assignments, 220 hit counts.')
    print('Mean degrees',*[round(np.mean([v[k] for v in records]),6)
                           for k in ('degree1','degree2','shared_degree')])


if __name__=='__main__':
    main()
