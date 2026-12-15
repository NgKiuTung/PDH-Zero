from pathlib import Path
import numpy as np,json
P=Path(__file__).resolve().parent
out={}
for j in [9,10]:
    z=np.load(P/f'branch{j}/paired.npz')
    y=z['y'];a=y[:,0]
    items=dict(rc=a)
    for name in ['branch8','branch9']:
        ids=z['ix'][z['bo' if j==9 and name=='branch9' else name]]
        v=a.copy();v[ids]=y[ids,1]
        items[name]=v
    for name,v in items.items():out.setdefault(name,[]).append(v)
out={k:np.concatenate(v) for k,v in out.items()}
res={}
for name in ['rc','branch8']:
    d=out['branch9']-out[name]
    rng=np.random.default_rng(10131)
    cis={}
    for col in [1,3,6,7,20,22]:
        vals,counts=np.unique(d[:,col],return_counts=True)
        samples=rng.multinomial(len(d),counts/len(d),size=10000)@vals
        cis[col]=np.quantile(samples*100/len(d),[.025,.975]).tolist()
    res[name]=dict(delta=d.sum(0).tolist(),ci100=cis)
print(res)
(P/'branch10/pooled.json').write_text(json.dumps(res,indent=2))
