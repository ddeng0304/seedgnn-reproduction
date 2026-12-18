"""E1 exploratory decomposition of the 20% setting. No models, no new samples."""
from pathlib import Path
import csv,sys
import numpy as np
here=Path(__file__).resolve().parent/'E1'/'outputs'
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow(['condition','graph_id','comparator','subset','size','different_assignment','gained','lost','net'])
for kind,idx in [('cycle',2),('external',6)]:
    for g in range(20):
        with np.load(here/f'graph_{g:02}.npz',allow_pickle=False) as data:
            truth=data['truth'];u=data['seed_src'];dest=data['seed_dst'][idx]
            supplied=np.full(500,-1)
            supplied[u]=dest
            masks={'initial_true':supplied==truth,
                   'initial_wrong':(supplied!=-1)&(supplied!=truth),
                   'other_blocked':(supplied==-1)&np.isin(truth,dest),
                   'other_free':(supplied==-1)&~np.isin(truth,dest)}
            assert np.all(np.sum(list(masks.values()),axis=0)==1)
            assert [int(x.sum()) for x in masks.values()]==([32,8,0,460] if kind=='cycle' else [32,8,8,452])
            a=data['pred'][idx,4,-1]
            for comparator,k in [('k6',0),('k2',2)]:
                b=data['pred'][idx,k,-1]
                new=a==truth;old=b==truth
                if k==0: assert not np.any(old[masks['other_blocked']])
                for name,mask in masks.items():
                    gain=int((new&~old&mask).sum())
                    loss=int((old&~new&mask).sum())
                    out.writerow([kind,g,comparator,name,mask.sum(),((a!=b)&mask).sum(),gain,loss,gain-loss])
