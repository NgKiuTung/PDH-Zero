import numpy as np,json,csv
from pathlib import Path
D=Path(__file__).resolve().parent/'branch13'
z=np.load(D/'paired.npz');y=z['y'];d=y[:,:,1]-y[:,:,0]
r=json.loads((D/'report.json').read_text());out={}
old=np.load(D.parent/'branch12/train.npy')
sel=np.isin(np.arange(256),json.loads((D/'plan.json').read_text())['selected'])
s=(old[:,2:,1]-old[:,2:,0])[:,:,[20,3,22,7,8,9]]
out['subsequent_changes']=[(s[m]!=0).any(1).sum(0).tolist() for m in (sel,~sel)]
rng=np.random.default_rng(13097)
ids=np.stack([rng.choice(len(y),96,replace=False) for _ in range(10000)])
for name in ['uniform','adaptive','all6']:
    m=z[name];assert m.sum()==96
    g=d[m]
    assert g.sum((0,1)).tolist()==r['results'][name]['delta']
    t={}
    for j in [20,3,1,22,8,9,6]:
        samples=d[:,:,j].sum(1)[ids].sum(1)
        obs=g[:,:,j].sum()
        t[r['columns'][j]]=dict(obs=int(obs),mean=float(samples.mean()),range=np.quantile(samples,[.025,.975]).tolist())
    for label,k in [('created',1),('prevented',-1),('unchanged',0)]:
        rows=g[g[:,:,8]==k]
        t[label]=dict(n=len(rows),delta=rows.sum(0).tolist())
    out[name]=t
with (D/'events.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f);w.writerow(['root','world','uniform','adaptive','principal0','principal1','earned0','earned1','feed0','feed1','winner_feed0','winner_feed1','net0','net1'])
    for i in np.flatnonzero(z['uniform']!=z['adaptive']):
        for j in range(4):
            if np.any(d[i,j,[3,22,8,9]]):w.writerow([i,j,int(z['uniform'][i]),int(z['adaptive'][i]),*y[i,j].T[[3,20,8,9,6]].flatten()])
(D/'diagnostics.json').write_text(json.dumps(out,indent=2))
print(out['adaptive'])
