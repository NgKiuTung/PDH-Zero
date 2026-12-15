import numpy as np,json,csv
from pathlib import Path
D=Path(__file__).resolve().parent/'branch14'
z=np.load(D/'paired.npz');y=z['y'];d=y[:,:,1]-y[:,:,0]
r=json.loads((D/'report.json').read_text());out={}
rng=np.random.default_rng(13097)
ids=np.stack([rng.choice(len(y),128,replace=False) for _ in range(10000)])
for name in ['random','stratified','wide','deep']:
    m=z[name];assert m.sum()==128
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
    w=csv.writer(f);w.writerow(['root','world','random','stratified','principal0','principal1','earned0','earned1','feed0','feed1','winner_feed0','winner_feed1','net0','net1'])
    for i in np.flatnonzero(z['random']!=z['stratified']):
        for j in range(4):
            if np.any(d[i,j,[3,22,8,9]]):w.writerow([i,j,int(z['random'][i]),int(z['stratified'][i]),*y[i,j].T[[3,20,8,9,6]].flatten()])
(D/'diagnostics.json').write_text(json.dumps(out,indent=2))
print(out['stratified'])
