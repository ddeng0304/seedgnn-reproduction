"""D4: post-hoc 1-hop and 3-hop evaluation on all 110 archived R1 inputs."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import scipy
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import torch

HERE=Path(__file__).resolve().parent
R1=HERE.parent/'R1'
A=json.loads((R1/'config.json').read_text())['author']
PUB=HERE.parents[1]/A['directory']
if not __debug__:
    raise RuntimeError('Assertions must be enabled')
sha=lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
for fn in ['GMAlgorithms.py','TestER.py','README.md']:
    assert sha(PUB/fn)==A['sha256'][fn]
sys.path.insert(0,str(PUB))
from GMAlgorithms import MultiHop

N=500
IDS=np.arange(N)
CFG=[('hop1',1,6,47),('hop3',3,2,49)]
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
def write(name,rows):
    with (HERE/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def refs():
    readme=(PUB/'README.md').read_text().splitlines()
    values=lambda ln: [float(v.strip().rstrip('%')) for v in readme[ln-1].strip().strip('|').split('|')[1:]]
    assert values(44)==list(range(0,21,2))
    for tag,hops,steps,ln in CFG:
        assert f'{hops}-hop (_T={steps}_)' in readme[ln-1]
    return {tag:values(ln) for tag,_,_,ln in CFG}

def neighbors(a):
    assert a.shape==(N,N) and np.array_equal(a.T,a)
    assert a.max()==1 and a.min()==0 and not a.diagonal().any()
    G1=torch.from_numpy(a).float()
    eyes=torch.eye(N)
    # TestER.py lines 57-60. Eliminate all distances less than three.
    G12=(((torch.mm(G1,G1)>0).float()-G1-eyes)>0).float()
    G13=(((torch.mm(G12,G1)>0).float()-G12-G1-eyes)>0).float()
    # Independent shortest-path check, no walk-count products.
    shortest=dijkstra(csr_matrix(a),directed=False,unweighted=True,limit=3)
    for d,g in enumerate((G1,G12,G13),1):
        assert g.dtype==torch.float32 and np.array_equal(g.numpy(),shortest==d)
    return {d:(g,csr_matrix(shortest==d,dtype=np.int64)) for d,g in [(1,G1),(3,G13)]}

def one_method(left,right,src,dst,truth,steps):
    # Start afresh, as in TestER.py lines 66-69 and 76-79.
    x,b1=left
    y,b2=right
    result=[torch.from_numpy(src),torch.from_numpy(dst)]
    u,v=src,dst
    hist=[]
    for _ in range(steps):
        result=MultiHop(x,y,result)
        # Sparse integer witness counts computed independently of the torch path.
        votes=(b1[:,u] @ b2[:,v].T).toarray()
        u,v=linear_sum_assignment(-votes)
        assert np.array_equal(result.numpy(),np.stack((u,v)))
        assert np.array_equal(u,IDS) and np.array_equal(np.sort(v),IDS)
        hist.append(v.copy())
    num=int(sum((result[1]==torch.from_numpy(truth)).float()))
    assert num==int(np.sum(v==truth))
    return num,np.array(hist,dtype=np.int16)

def main():
    print('D4 archived R1 inputs only, torch float32 CPU vs SciPy sparse int64')
    print('torch',torch.__version__,'SciPy',scipy.__version__,'numpy',np.__version__)
    print('author',A['commit'])
    print('check_hops.py sha256',sha(Path(__file__)))
    with (R1/'results'/'per_pair.csv').open(encoding='utf-8-sig') as f:
        ix={r['graph_id']:r for r in csv.DictReader(f) if r['method']=='seedgnn'}
    assert len(ix)==110
    ref=refs()
    records,summary=[],[]
    histories={k:[] for k,*_ in CFG}
    graph_ids=[]
    for level,pct in enumerate(range(0,21,2)):
        for it in range(10):
            key=f'R1_{pct:02d}_{it:02d}'
            file=R1/'results'/'pairs'/key/'inputs.npz'
            fingerprint=sha(file)
            assert fingerprint==ix[key]['input_sha256']
            with np.load(file,allow_pickle=False) as d:
                a,b,u,v,t=[d[k] for k in ('A1','A2','seed_src','seed_dst','truth')]
            assert len(u)==5*pct and np.array_equal(t[u],v) and np.array_equal(np.sort(t),IDS)
            l,r=neighbors(a),neighbors(b)
            graph_ids.append(key)
            for tag,hops,steps,_ in CFG:
                correct,hist=one_method(l[hops],r[hops],u,v,t,steps)
                histories[tag].append(hist)
                records.append(dict(graph_id=key,theta_pct=pct,n_seeds=len(u),method=tag,rounds=steps,
                                    correct=correct,accuracy_pct=correct/5,input_sha256=fingerprint))
        for tag,hops,steps,ln in CFG:
            hits=[rec['correct'] for rec in records if rec['theta_pct']==pct and rec['method']==tag]
            assert len(hits)==10
            observed=sum(hits)/50
            sd=np.std(hits,ddof=0)/5
            # Recreate TestER.py's float32 aggregation and printed precision.
            tstd,tmean=torch.std_mean(torch.tensor(hits,dtype=torch.float32)/N,unbiased=False)
            assert round(tmean.item(),4)==round(observed/100,4)
            assert np.isclose(tstd.item()*100,sd,atol=1e-5)
            published=ref[tag][level]
            implied=round(published*50,6)
            summary.append(dict(theta_pct=pct,method=tag,rounds=steps,n_pairs=10,
                                correct_total=sum(hits),mean_pct=observed,sd_pp=round(float(sd),6),
                                readme_line=ln,reference_pct=published,diff_pp=round(observed-published,4),
                                reference_implied_hits=implied,on_5000_grid=int(implied.is_integer())))
            print(f'{pct:2d}% {tag} mean {observed:.2f} sd {sd:.3f} reference {published:.2f} diff {observed-published:+.2f}')
    assert len(set(graph_ids))==len(graph_ids)==110
    assert len(records)==220 and len(summary)==22
    write('per_pair.csv',records)
    write('summary.csv',summary)
    np.savez_compressed(HERE/'assignments.npz',graph_ids=np.array(graph_ids),**histories)
    print('PASS 220 graph distance matrices, 880 assignments, 220 accuracy counts, 22 aggregates')
    print('Both paths use SciPy linear_sum_assignment. No independent solver claimed.')

if __name__=='__main__':
    with torch.inference_mode():
        main()
