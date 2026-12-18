"""Exploratory only. Cross-tabulate already saved k2 matches by hold-out support."""
from pathlib import Path
import csv, json, sys
import numpy as np
home=Path(__file__).resolve().parent/'E1'
config=json.loads((home/'protocol.json').read_text())
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow(['condition','error_pct','supported','initially_correct','still_correct_k2','lost_k2','retention_pct'])
for cond in [['clean',0],['cycle',20],['external',20]]:
    idx=config['conditions'].index(cond)
    k=config['methods'].index('k2')
    table=np.zeros((2,2),int)
    for g in range(20):
        with np.load(home/'outputs'/f'graph_{g:02d}.npz',allow_pickle=False) as d:
            u=d['seed_src']
            truth=d['truth'][u]
            correct=d['seed_dst'][idx]==truth
            keep=d['support'][idx]
            hit=d['pred'][idx,k,-1,u]==truth
            for b in (0,1):
                subset=correct & (keep==b)
                table[b]+=[subset.sum(),(subset & hit).sum()]
    assert table[:,0].sum()==(640 if cond[1] else 800)
    for b,(n,hits) in enumerate(table):
        w.writerow([*cond,b,n,hits,n-hits,f"{100*hits/n:.3f}"])
