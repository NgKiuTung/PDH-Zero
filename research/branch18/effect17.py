from pathlib import Path
import json,numpy as np,csv
D=Path(__file__).resolve().parent/'branch17'
z=np.load(D/'results.npz')
y=z['y'];d=y[:,:,1]-y[:,:,0];s=z['strata'];o=z['opened'];p=z['pc_cal']
assert y.shape==(384,8,2,23)
assert np.array_equal(y[:,:,0,8],np.broadcast_to(y[:,:1,0,8],(384,8)))
assert np.array_equal(y[:,:,1,8],np.broadcast_to(y[:,:1,1,8],(384,8)))
cols=[20,3,22,7,8,9]
truth=d[:,:,cols].mean(1)/[12,8,1,1,1,1]
rng=np.random.default_rng(17109)
def stats(g):
    n=len(g)
    if not n:return dict(n=0)
    idx=rng.integers(n,size=(10000,n))
    return dict(n=n,delta=g.sum((0,1)).tolist(),lost=int((g[:,:,22]<0).sum()),added=int((g[:,:,22]>0).sum()),
        ci={k:np.quantile(g[:,:,k].mean(1)[idx].mean(1)*100,[.025,.975]).tolist() for k in [20,3,1,22,7,8,9,6]})
def split(x):
    a=x[:,:4].sum(1);b=x[:,4:].sum(1)
    return dict(agree=int((a*b>0).sum()),reverse=int((a*b<0).sum()),ties=int((a*b==0).sum()),events=int((x!=0).sum()),histories=int((x!=0).any(1).sum()))
u=d[:,:,20]-d[:,:,3]+6*d[:,:,22]+2*d[:,:,7]-d[:,:,8]-6*d[:,:,9]
stability={j:split(d[:,:,j]) for j in cols}
stability['utility']=split(u)
strata={name:stats(d[m]) for name,m in [('qualification',s==0),('potential',s==1),('close',s==2),('open',o),('closed',~o),('veto',~z['protect'])]}
pred={}
idx=rng.integers(384,size=(10000,384))
for k in ['pc_cal','smooth_cal','pc','smooth','mean']:
    err=(z[k]-truth)**2-truth**2
    pred[k]=dict(by_task=err.mean(0).tolist(),no_feed=float(err[:,[0,1,2,3,5]].mean()),attack_defense=float(err[:,:4].mean()),ci=np.quantile(err[:,:4].mean(1)[idx].mean(1),[.025,.975]).tolist())
pol={}
for k in ['pc_cal_positive','pc_cal','guard']:
    m=z[k+'_mask']
    g=d[m]
    pol[k]=dict(n=int(m.sum()),by_stratum=[stats(d[m&(s==i)]) for i in range(3)],saved=int((-g[:,:,3]).clip(0).sum()),added_principal=int(g[:,:,3].clip(0).sum()),common=int(y[m,:,:,3].min(2).sum()))
    for key,v in [('created',1),('prevented',-1),('unchanged',0)]:
        mask=m&(d[:,0,8]==v)
        pol[k][key]=stats(d[mask])
out=dict(stability=stability,strata=strata,models=pred,policies=pol)
(D/'effects.json').write_text(json.dumps(out,indent=2))
with (D/'histories.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f)
    w.writerow(['history','group','opponent_meld','positive','guard','rank','feed_prediction','feed_delta','earned_delta','principal_delta','high_lost','high_added','fed_winner_delta','net_delta'])
    for i,g in enumerate(d):
        w.writerow([i,['qualification','potential','close'][s[i]],int(o[i]),int(z['pc_cal_positive_mask'][i]),int(z['guard_mask'][i]),int(z['pc_cal_mask'][i]),p[i,4],g[0,8],g[:,20].sum(),g[:,3].sum(),(g[:,22]<0).sum(),(g[:,22]>0).sum(),g[:,9].sum(),g[:,6].sum()])
print(stability)
