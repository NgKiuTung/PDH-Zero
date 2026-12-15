import numpy as np,json
from pathlib import Path
P=Path(__file__).resolve().parent
z=[np.load(P/f/'results.npz') for f in ['branch15','confirm15']]
def get(k):return np.concatenate([a[k] for a in z])
y=get('y');d=y[:,:,1]-y[:,:,0]
t=(d[:,:,[20,3,22,7,8,9]]/[12,8,1,1,1,1]).mean(1)
idx=np.random.default_rng(15273).integers(len(d),size=(10000,len(d)),dtype=np.int32)
def ci(v):return np.quantile(v[idx].mean(1),[.025,.975]).tolist()
out={}
for k in ['zero','reg','plain','smooth','pc','pc_cal','smooth_cal','plain_cal']:
    err=(get(k)-t)**2
    out[k]=dict(mse=float(err.mean()),vs_zero=ci((err-t*t).mean(1)))
    for suffix in ['','_positive']:
        key=k+suffix+'_mask'
        if key not in z[0]:continue
        m=get(key)
        g=d*m[:,None,None]
        a=dict(n=int(m.sum()),delta=g.sum((0,1)).tolist(),lost=int((g[:,:,22]<0).sum()),added=int((g[:,:,22]>0).sum()))
        if k=='pc_cal':
            a['ci100']={j:ci(g[:,:,j].mean(1)*100) for j in [3,20,22,6,8,9]}
            a['feed_groups']={s:dict(n=int((d[m,:,8]==i).sum()),delta=d[m][d[m,:,8]==i].sum(0).tolist()) for i,s in [(1,'created'),(-1,'prevented'),(0,'unchanged')]}
        out[k][suffix or 'rank']=a
(P/'branch15/pooled.json').write_text(json.dumps(out,indent=2))
for k in out:print(k,out[k]['mse'],out[k]['vs_zero'])
print(out['pc_cal'])
