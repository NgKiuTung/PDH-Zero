"""Exploratory decomposition of absolute prediction and within-node ordering."""
import json,numpy as np
from pathlib import Path
P=Path(__file__).resolve().parent
def diagnose(folder):
    D=P/folder
    z=np.load(D/'decision.npz')
    y=np.load(D/'y.npy')[:,0].astype(float)
    n=len(y)
    out={}
    rng=np.random.default_rng(2077)
    def ci(x):
        return np.quantile(np.concatenate([x[rng.integers(n,size=(100,n))].mean(1) for _ in range(100)]),[.025,.975]).tolist()
    for name,truth in [('cost',y[:,:,3]),('high',y[:,:,22]*(1-y[:,::-1,22])),('feed',y[:,:,8])]:
        pred=z[name].astype(float)
        # Against the same forecast averaged over actions. Negative differences favor separate predictions.
        pooled=pred.mean(1,keepdims=True)
        err=((truth-pred)**2-(truth-pooled)**2).mean(1)
        f=truth[:,1]-truth[:,0]
        g=pred[:,1]-pred[:,0]
        out[name]=dict(separate_minus_pooled_mse=err.mean(),ci=ci(err),different=int((f!=0).sum()),correct=int((f*g>0).sum()),ties=int(((g==0)&(f!=0)).sum()))
    for name in ['main512','cost512','b19512']:
        sel=z[name]
        assert sel.sum()==512
        v=(y[:,1]-y[:,0])*sel[:,None]
        out[name]=dict(feed_at_principal_change=int(((v[:,3]!=0)&(v[:,8]!=0)).sum()),principal_change=int((v[:,3]!=0).sum()),principal_delta_when_feed_diff=v[v[:,8]!=0,3].sum(),principal_delta_when_feed_same=v[v[:,8]==0,3].sum(),high_at_risk=int(y[sel,0,22].sum()),high_lost=int((v[:,22]<0).sum()))
    for key in ['b19512','main512']:
        g=(z['cost512'].astype(float)-z[key])[:,None]*(y[:,1]-y[:,0])
        out['cost_vs_'+key]={j:[g[:,j].sum(),ci(100*g[:,j])] for j in [3,22,20,8]}
    return out
for name in ['branch20','confirm20']:
    x=diagnose(name)
    (P/name/'diagnostics.json').write_text(json.dumps(x,indent=2))
    print(name,x['cost'],x['high'],x['cost512'])
