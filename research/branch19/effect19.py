import numpy as np, json,hashlib,csv
from pathlib import Path
P=Path(__file__).resolve().parent
D=P/'branch19'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
L=read(D/'lock.json')
assert sha(Path(__file__))==L['analysis'] and sha(D/'decision.npz')==L['decision']
assert sha(D/'y.npy')==read(D/'audit.json')['sha']
z=np.load(D/'decision.npz')
y=np.load(D/'y.npy')[:,0].astype(float)
d=y[:,1]-y[:,0]
assert len(d)==4096
g=d[:,8];diff=g!=0
rng=np.random.default_rng(1901)
def ci(x):
    x=np.asarray(x,float)
    return np.quantile(np.concatenate([x[rng.integers(len(x),size=(250,len(x)))].mean(1) for _ in range(40)]),[.025,.975]).tolist()
out=dict(n=len(g),changed=int(diff.sum()),baseline=y[:,0].sum(0).tolist())
scores={};hits={};errors={};masks={}
for name,key,rk in [('old','old','old_rank'),('new','prob','rank')]:
    p=z[key];r=z[rk]
    scores[name]=s=p[:,0]-p[:,1]
    hits[name]=(-np.sign(s[diff])*g[diff]+1)/2
    errors[name]=((p-y[:,:,8])**2).mean(1)
    out[name]=dict(correct=hits[name].sum(),ties=int((s[diff]==0).sum()),brier=errors[name].mean())
    ok=z['protect']&(s>0)&(r>0)
    masks[name+'_online']=ok
    for k in [256,512]:
        for tag,valid in [('risk',s>0),('guard',ok)]:
            idx=np.flatnonzero(valid)
            m=np.zeros(len(g),bool)
            m[idx[np.argsort(-s[idx],kind='stable')[:k]]]=True
            masks[f'{name}_{tag}_{k}']=m
out['direction_ci']=ci(hits['new']-hits['old'])
out['brier_ci']=ci(errors['new']-errors['old'])
out['policies']={}
for name,m in masks.items():
    a=d*m[:,None]
    out['policies'][name]=dict(n=int(m.sum()),delta=a.sum(0).tolist(),lost=int((a[:,22]<0).sum()),added=int((a[:,22]>0).sum()),created=int((a[:,8]>0).sum()),prevented=int((a[:,8]<0).sum()),principal_saved=-a[:,3].clip(max=0).sum(),principal_added=a[:,3].clip(min=0).sum())
for tag in ['risk','guard']:
    a=masks['new_'+tag+'_512'];b=masks['old_'+tag+'_512']
    out[tag+'_diff_ci100']={k:ci((a.astype(float)-b)*d[:,k]*100) for k in [8,3,20,22]}
    out[tag+'_vs_base_ci100']={k:ci(a*d[:,k]*100) for k in [8,3,20,22]}
B=P/'branch18'
assert sha(B/'y.npy')==read(B/'audit.json')['sha']
v=np.load(B/'y.npy')[:512,:,:,8].astype(float)
stats=np.array([n['agreement'][1:] for i in range(32) for n in read(B/'test'/str(i)/'nodes.json')['roots']])
match,total=stats.transpose(2,0,1)
out['stress']={}
for p in [.5,.55,.65]:
    ll=(2*match-total)*.5*np.log(p/(1-p))
    w=np.exp(ll-ll.max(1,keepdims=True));w/=w.sum(1,keepdims=True)
    pred=(w[:,:,None]*v[:,1:]).sum(1)
    err=((pred-v[:,0])**2).mean(1)
    if p==.5:ref=err
    out['stress'][p]=dict(brier=err.mean(),ess=(1/(w*w).sum(1)).mean(),ci=ci(err-ref))
with (D/'histories.csv').open('w',newline='') as f:
    wr=csv.writer(f);wr.writerow(['id','old','new',*masks,'feed','principal','horse','share','earned','high','net'])
    for i,row in enumerate(d):wr.writerow([i,scores['old'][i],scores['new'][i],*[int(m[i]) for m in masks.values()],*row[[8,3,4,2,20,22,6]]])
(D/'effects.json').write_text(json.dumps(out,indent=2))
print(out['old'],out['new'],out['direction_ci'])
