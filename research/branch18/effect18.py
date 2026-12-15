import json,numpy as np,hashlib,csv
from pathlib import Path
D=Path(__file__).resolve().parent/'branch18'
def read(f):return json.loads((D/f).read_bytes())
def digest(f):return hashlib.sha256((D/f).read_bytes()).hexdigest()
L=read('lock.json')
assert digest('decision.npz')==L['decision'] and digest('y.npy')==read('audit.json')['sha']
z=np.load(D/'decision.npz')
y=np.load(D/'y.npy').astype(float)
d=y[:,:,1]-y[:,:,0]
nodes=[n for j in range(40) for n in read(f'test/{j}/nodes.json')['roots']]
valid=np.array([n['changed'] for n in nodes])
match=np.array([v for n in nodes for v in n['agreement'] if v]).sum(0)
rng=np.random.default_rng(18002)
cols=[8,9,17,22,20,3,4,2,6,7,19]
report=dict(accepted=int(valid.sum()),match=match.tolist(),cols=cols)
for key,r in [('natural',np.arange(512)),('enriched',np.arange(512,640))]:
    b=y[r,0,:,8];p=z['prob'][r];e=((b-p)**2).mean(1);base=((b-L['prior'])**2).mean(1)
    idx=rng.integers(len(r),size=(10000,len(r)))
    def ci(a):return np.quantile(a[idx].mean(1),[.025,.975]).tolist()
    g=d[r,0,8]
    w=valid[r,1:]
    out=dict(brier=e.mean(),constant=base.mean(),ci=ci(e-base),correct=int(((p[:,1]-p[:,0])*g>0).sum()),diff=int((g!=0).sum()),feed_flip=int(((d[r,1:,8]!=g[:,None])&w).any(1).sum()))
    for name in ['lower','mask']:
        m=z[name][r]
        a=d[r,0]*m[:,None]
        v=d[r,1:]*w[:,:,None]*m[:,None,None]
        out[name]=dict(n=int(m.sum()),delta=a[:,cols].sum(0).tolist(),lost=int((a[:,22]<0).sum()),added=int((a[:,22]>0).sum()),created=int((a[:,8]>0).sum()),prevented=int((a[:,8]<0).sum()),ci100={k:ci(100*a[:,k]) for k in [8,3,20,22]},stress_delta=v[:,:,cols].sum((0,1)).tolist(),stress_pairs=int(w.sum()),changed_pairs=int(w[m].sum()))
    report[key]=out
print(report)
(D/'effects.json').write_text(json.dumps(report,indent=2))
with (D/'histories.csv').open('w',newline='') as f:
    wr=csv.writer(f);wr.writerow(['id','enriched','feed0','feed1','rank','protected_switch','valid_alternatives',*['delta_'+str(k) for k in cols]])
    for i,n in enumerate(nodes):wr.writerow([i,int(i>=512),*z['prob'][i],z['rank'][i],int(z['mask'][i]),int(valid[i].sum()),*d[i,0,cols]])
