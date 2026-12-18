"""Post-hoc paired density replay on D2, plus R1 mean absolute errors."""
import argparse
import csv
import hashlib
from pathlib import Path
import sys
from datetime import datetime
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
D2 = BASE/'D2/results/audit.npz'
N = 500
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def gaps():
    rows = read(BASE/'R1/results/summary.csv')
    figure = read(BASE.parent/'02_过程记录/论文核对/figure6a_vs_readme.csv')
    for name, label in [('seedgnn','SeedGNN'),('hop2','2-hop')]:
        values = [r for r in rows if r['method']==name]
        figs = [r for r in figure if r['method']==label]
        assert [int(r['theta_pct']) for r in values]==[int(r['theta_pct']) for r in figs]==list(range(0,21,2))
        assert all(float(x['reference_pct'])==float(y['readme_pct']) for x,y in zip(values,figs))
        for col in ('readme_pct','figure_approx_pct'):
            err=np.array([abs(float(a['mean_accuracy'])*100-float(b[col])) for a,b in zip(values,figs)])
            print(label,col, 'absolute_pp', [round(x.item(),2) for x in err])
            print('MAE_pp %.4f  over10_theta_pct %s  MAE_without_zero_pp %.4f' %
                (err.mean(),(np.flatnonzero(err>10)*2).tolist(),err[1:].mean()))

def replay(dest,graphs,truth,order):
    import torch
    sys.path.insert(0,str(BASE/'R1'))
    import run_r1 as r
    model,_ = r.setup()
    assert not dest.exists()
    pred=np.empty((200,2,6,N),dtype=np.int16)
    tri=np.triu_indices(N,1)
    src=torch.tensor(order[:,:30], dtype=torch.long)
    with torch.inference_mode():
        for i in range(200):
            y=torch.tensor(truth[i],dtype=torch.long)
            a=np.zeros((4,N,N),dtype=np.float32)
            a[:,tri[0],tri[1]]=np.unpackbits(graphs[i],axis=1)[:,:len(tri[0])]
            a=torch.from_numpy(a+a.transpose(0,2,1))
            assert torch.all(a[:2]<=a[2:])
            for k in [0,1]:
                pred[i,k]=r.seedgnn(model,a[2*k],a[2*k+1],[src[i],y[src[i]]],y)[0]
    np.savez_compressed(dest,history=pred)
    return pred

def main():
    assert __debug__
    parser=argparse.ArgumentParser()
    parser.add_argument('--new',type=Path,help='Re-evaluate the same D2 inputs into a new .npz')
    dest=parser.parse_args().new
    gaps()
    with np.load(D2,allow_pickle=False) as data:
        y,order,old = data['truth'],data['seed_order'],data['pred']
        if dest:
            assert dest.suffix=='.npz'
            print(datetime.now().astimezone().isoformat(),'D2 sha256',hashlib.sha256(D2.read_bytes()).hexdigest())
            pred=replay(dest,data['graphs'],y,order)
            print(datetime.now().astimezone().isoformat(),'replay finished')
        else:
            with np.load(HERE/'layers.npz',allow_pickle=False) as f:
                pred=f['history']
    assert pred.shape==(200,2,6,N)
    assert np.array_equal(pred[:,:,-1,:],old[:,[0,2],0,:])
    assert np.all(np.sort(pred,axis=-1)==np.arange(N))
    good=pred==y[:,None,None,:]
    assert np.take_along_axis(good,order[:,None,None,:30],axis=-1).all()
    hit=good.sum(axis=3)
    print('PASS 2400 permutations, seed clamps and 400 final matches against D2.')
    for name,arr in [('base_pct',hit[:,0]),('denser_pct',hit[:,1]),('denser_minus_base_pp',hit[:,1]-hit[:,0])]:
        print(name, ', '.join(f'{v:.3f}' for v in arr.mean(axis=0)/5))
    print('pairs with strictly higher final accuracy after density change',int((hit[:,1,-1]>hit[:,0,-1]).sum()))

if __name__=='__main__':
    main()
