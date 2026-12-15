from pathlib import Path
import json,numpy as np
D=Path(__file__).resolve().parent/'confirm15'
z=np.load(D/'results.npz')
r=json.loads((D/'report.json').read_text())
y=z['y'];d=y[:,:,1]-y[:,:,0]
t=d[:,:,[20,3,22,7,8,9]]/[12,8,1,1,1,1]
# Cross-products of disjoint worlds estimate squared conditional mean, not squared sample mean.
signal=(t.sum(1)**2-(t*t).sum(1))/12
idx=np.random.default_rng(15099).integers(512,size=(10000,512))
def ci(v):return np.quantile(v[idx].mean(1),[.025,.975]).tolist()
out=dict(signal=signal.mean(0).tolist(),ci=[ci(signal[:,i]) for i in range(6)],observed=(t.mean(1)**2).mean(0).tolist())
for key in ['pc_cal','pc_cal_positive']:
    if key+'_mask' not in z:continue
    m=z[key+'_mask']
    g=d[m]
    assert g.sum((0,1)).tolist()==r['policies'][key]['delta']
    a={}
    for name,k in [('created',1),('prevented',-1),('unchanged',0)]:
        rows=g[g[:,:,8]==k]
        a[name]=dict(n=len(rows),delta=rows.sum(0).tolist())
    out[key]=a
(D/'diagnostics.json').write_text(json.dumps(out,indent=2))
print(out)
