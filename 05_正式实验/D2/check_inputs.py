"""Verify D2 directly from stored graphs, truth, and permutations. No model is called."""
import csv, hashlib, json
from pathlib import Path
import numpy as np
import torch
home=Path(__file__).resolve().parent
folder=home/'results'
notes=(home/'run.log').read_text()
for name in ('run.py','plan.json'):
    assert hashlib.sha256((home/name).read_bytes()).hexdigest() in notes
with (folder/'counts.csv').open() as fh: rows=list(csv.DictReader(fh))
with np.load(folder/'audit.npz',allow_pickle=False) as f:
    graphs=f['graphs']; order=f['seed_order']; truth=f['truth']; pred=f['pred']
assert len(rows)==600 and graphs.shape==(200,4,15594)
torch.set_num_threads(2)
n=500
tri=np.triu_indices(n,1)
k=np.random.default_rng(800000).binomial(n,.06,size=200)
assert pred.shape==(200,3,2,n)
for i in range(200):
    # Draw the independent upper triangles and then apply the hidden permutation.
    gen=torch.Generator().manual_seed(700000+i)
    U,V,W=(torch.rand(n,n,generator=gen).numpy() for _ in range(3))
    y=torch.randperm(n,generator=gen).numpy()
    perm=torch.randperm(n,generator=gen).numpy()
    assert np.array_equal(order[i],perm) and np.array_equal(truth[i],y)
    stored=[]
    for q in (.01,.01/.8):
        for j,R in enumerate((V,W)):
            a=np.triu((U<q)&(R<.8),1)
            a=a|a.T
            if not j:a=a[np.ix_(y,y)]
            stored.append(np.packbits(a[tri]))
    assert np.array_equal(stored,graphs[i]),i
    for j in range(3):
        record=rows[3*i+j]
        m=[30,k[i],30][j]
        assert m==int(record['k'])
        assert np.array_equal(pred[i,j,0,perm[:m]],y[perm[:m]])
        for z,method in enumerate(('seedgnn','hop2')):
            assert np.array_equal(np.sort(pred[i,j,z]),np.arange(n))
            assert (pred[i,j,z]==y).sum()==int(record[method])
print("PASS: 200 independent random streams, 800 adjacency matrices (including the paired sensitivity variant), 1200 assigned permutations.")
print("block,variant,seedgnn_pct,hop2_pct")
for block in range(20):
    for j,name in enumerate(('fixed','bernoulli','marginal')):
        part=rows[block*30+j:(block+1)*30:3]
        print(block,name,*(sum(int(x[v]) for x in part)/50 for v in ('seedgnn','hop2')),sep=',')
