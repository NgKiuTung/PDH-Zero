import numpy as np,json
from pathlib import Path
D=Path(__file__).resolve().parent/'branch19'
z=np.load(D/'decision.npz')
y=np.load(D/'y.npy')[:,0].astype(float)
d=y[:,1]-y[:,0]
s=z['prob'][:,0]-z['prob'][:,1]
result={}
for name,m in [('risk',s>0),('structure',(s>0)&z['protect']),('rank',(s>0)&(z['rank']>0)),('both',z['mask'])]:
    for k in (256,512):
        ix=np.flatnonzero(m)
        assert len(ix)>=k
        a=d[ix[np.argsort(-s[ix],kind='stable')[:k]]]
        result[name+str(k)]=a.sum(0)[[8,22,3,20,6]].tolist()
print(result)
(D/'ablation.json').write_text(json.dumps(result,indent=2))
