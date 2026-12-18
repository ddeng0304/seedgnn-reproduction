"""D2 diagnostic at 6 percent only. No optimization or training."""
from pathlib import Path
import csv, json, hashlib, sys, argparse, time
import numpy as np
import torch
here=Path(__file__).resolve().parent
plan=json.loads((here/'plan.json').read_text())
sys.path.insert(0,str(here.parent/'R1'))
import run_r1 as r
def hashfile(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def save_csv(file,rows):
    with file.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def run(dest):
    dest.mkdir(exist_ok=False)
    model,gm=r.setup()
    print('protocol',hashfile(here/'plan.json'),'script',hashfile(__file__),'torch',torch.__version__)
    n,p,s,t=map(plan.get,['n','base_p','s','theta'])
    assert (n,p,s,t)==(500,.01,.8,.06)
    B=plan['batch']
    rows=[]; inputs=[]; orders=[]; truths=[]; preds=[]
    counts=np.random.default_rng(plan['binom_seed']).binomial(n,t,size=plan['n_pairs'])
    for i,m in enumerate(counts):
        seed=plan['rng_start']+i
        torch.manual_seed(seed)
        a,b,uv,y=gm.SynGraph(n,p,s,1.)
        torch.manual_seed(seed)
        a1,b1,ss,y1=gm.SynGraph(n,p/s,s,t)
        assert torch.equal(y,y1) and torch.equal(uv[0][:30],ss[0])
        assert (a<=a1).all() and (b<=b1).all()
        order=uv[0].numpy()
        a0=np.stack([a.numpy(),b.numpy(),a1.numpy(),b1.numpy()]).astype(np.uint8)
        inputs.append(np.packbits(a0[:,np.triu_indices(n,k=1)[0],np.triu_indices(n,k=1)[1]],axis=1))
        orders.append(order);truths.append(y.numpy())
        for tag,x,z,k in [('fixed',a,b,30),('bernoulli',a,b,int(m)),('marginal',a1,b1,30)]:
            init=[u[:k] for u in uv]
            with torch.inference_mode():
                net=r.seedgnn(model,x,z,init,y)[0][-1]
                hop=r.hop2(gm,x,z,init)[0][-1]
            preds.append([net,hop])
            rows.append(dict(i=i,seed=seed,variant=tag,k=k,edges1=int(x.sum()/2),edges2=int(z.sum()/2),
                             seedgnn=int((net==y.numpy()).sum()),hop2=int((hop==y.numpy()).sum())))
        if (i+1)%B==0: print(time.strftime('%FT%T%z'),i+1,flush=True)
    save_csv(dest/'counts.csv',rows)
    np.savez_compressed(dest/'audit.npz',graphs=np.asarray(inputs),seed_order=np.asarray(orders,dtype=np.int16),
                        truth=np.asarray(truths,dtype=np.int16),pred=np.asarray(preds,dtype=np.int16).reshape(len(inputs),3,2,n))
    check(dest,True)
def check(dest,save=False):
    with (dest/'counts.csv').open() as f:rows=list(csv.DictReader(f))
    n=plan['n']; G=plan['n_pairs']; B=plan['batch']
    truthset=np.arange(n)
    ks=np.random.default_rng(plan['binom_seed']).binomial(n,plan['theta'],size=G)
    with np.load(dest/'audit.npz',allow_pickle=False) as f:
        Y,src,pred,graph=(f[k] for k in ('truth','seed_order','pred','graphs'))
    assert (len(rows),len(Y),pred.shape)==(3*G,G,(G,3,2,n))
    assert (np.sort(pred,axis=-1)==truthset).all() and (np.sort(Y)==truthset).all() and (np.sort(src)==truthset).all()
    hits=(pred==Y[:,None,None,:]).sum(axis=-1)
    edgecounts=np.unpackbits(graph,axis=-1).sum(-1)
    tags=['fixed','bernoulli','marginal']
    for i,row in enumerate(rows):
        g,j=divmod(i,3)
        k=int(row['k'])
        assert g==int(row['i']) and int(row['seed'])==plan['rng_start']+g and row['variant']==tags[j]
        assert k==[30,ks[g],30][j] and (pred[g,j,0,src[g,:k]]==Y[g,src[g,:k]]).all()
        assert np.array_equal(edgecounts[g,(2 if j==2 else 0):][:2],[int(row['edges1']),int(row['edges2'])])
        assert np.array_equal(hits[g,j],[int(row[m]) for m in ['seedgnn','hop2']])
    summaries=[]
    for j,tag in enumerate(tags):
        for v,name in enumerate(['seedgnn','hop2']):
            data=hits[:,j,v]/5
            blocks=data.reshape(-1,B).mean(axis=1)
            paired=(hits[:,j,v]-hits[:,0,v])/5
            summaries.append(dict(variant=tag,method=name,n=G,mean_pct=round(data.mean(),5),
                              sd_pp=round(data.std(ddof=1),5),se_pp=round(data.std(ddof=1)/G**.5,5),
                              min_block_pct=round(min(blocks),4),max_block_pct=round(max(blocks),4),
                              change_pp=round(paired.mean(),5),paired_se_pp=round(paired.std(ddof=1)/G**.5,5)))
    if save:save_csv(dest/'summary.csv',summaries)
    with (dest/'summary.csv').open() as f:
        assert list(csv.DictReader(f))==[{k:str(v) for k,v in row.items()} for row in summaries]
    print((dest/'summary.csv').read_text(),end='')
    print('PASS: 200 seeds, 600 variant rows, 1200 final assignments, 6 summaries.')
if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--new',type=Path,help='Recreate the diagnostic in a new folder')
    opts=args.parse_args()
    assert __debug__
    if opts.new:run(opts.new)
    else:check(here/'results')
