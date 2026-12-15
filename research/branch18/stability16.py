from pathlib import Path
import numpy as np,json,csv,hashlib
P=Path(__file__).resolve().parent;D=P/'branch16'
assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest()==(D/'stability.sha256').read_text().strip()
z=np.load(D/'results.npz')
y=z['y'];d=(y[:,:,1]-y[:,:,0]).astype(float)
assert y.shape==(256,16,2,23)
assert np.array_equal(d[:,:,6],d[:,:,0]-d[:,:,1]-d[:,:,2])
assert np.array_equal(d[:,:,1],d[:,:,3]+d[:,:,4])
idx=np.random.default_rng(16081).integers(256,size=(10000,256))
def ci(x):return np.quantile(x,[.025,.975]).tolist()
def describe(x):return dict(mean=float(x.mean()),ci=ci(x[idx].mean(1)))
def signs(a,b):
    joint=a*b
    return dict(agree=int((joint>0).sum()),reverse=int((joint<0).sum()),one_tie=int(((a==0)^(b==0)).sum()),both_tie=int(((a==0)&(b==0)).sum()))
def stability(x):
    avg=x.mean(1);noise=x.var(1,ddof=1)
    between=avg.var(ddof=1)-noise.mean()/16
    stat=avg[idx].var(1,ddof=1)-noise[idx].mean(1)/16
    power=avg**2-noise/16
    assert np.allclose(power,((x.sum(1))**2-(x*x).sum(1))/(16*15))
    return dict(mean=describe(avg),within=float(noise.mean()),between=float(between),between_ci=ci(stat),
        power=describe(power),zero_mse=float((avg**2).mean()),counts={n:signs(x[:,:n].sum(1),x[:,8:8+n].sum(1)) for n in [2,4,8]},
        mixed=int(((x.max(1)>0)&(x.min(1)<0)).sum()),changed=int((x!=0).any(1).sum()))
names={20:'earned',3:'principal',22:'high',7:'win',8:'feed',9:'fed_winner',1:'direct',6:'net',19:'direct_to_fed'}
u=d[:,:,20]-d[:,:,3]+6*d[:,:,22]+2*d[:,:,7]-d[:,:,8]-6*d[:,:,9]
st={s:stability(d[:,:,k]) for k,s in names.items()}
st['utility']=stability(u)
def policy(m,section):
    raw=d[:,section];g=raw*m[:,None,None]
    return dict(n=int(m.sum()),delta=g.sum((0,1)).tolist(),lost=int((g[:,:,22]<0).sum()),added=int((g[:,:,22]>0).sum()),
        utility=describe(u[:,section].mean(1)*m),ci100={k:ci(g[:,:,k].mean(1)[idx].mean(1)*100) for k in names})
pol={}
for name,x in [('utility',u),('high',d[:,:,22]),('avoid_principal',-d[:,:,3]),('avoid_feed',-d[:,:,8])]:
    m=x[:,:8].mean(1)>0
    pol[name]=[policy(m,slice(0,8)),policy(m,slice(8,16))]
events={}
for mode in ['pc_cal','pc_cal_positive','pc','smooth_cal']:
    if mode+'_mask' not in z:continue
    m=z[mode+'_mask'];g=d[m]
    r=policy(m,slice(None))
    for label,k in [('created',1),('prevented',-1),('unchanged',0)]:
        q=g[g[:,:,8]==k]
        r[label]=dict(n=len(q),delta=q.sum(0).tolist())
    r['principal_saved']=float((-g[:,:,3]).clip(0).sum())
    r['principal_added']=float(g[:,:,3].clip(0).sum())
    r['common_principal']=float(y[m,:,:,3].min(2).sum())
    r['halves']=[g[:,j:j+8].sum((0,1)).tolist() for j in [0,8]]
    events[mode]=r
with (D/'directions.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f);w.writerow(['root','rank','positive']+[k+t for k in [*names.values(),'utility'] for t in ['_first8','_last8']])
    for i in range(256):
        w.writerow([i,int(z['pc_cal_mask'][i]),int(z['pc_cal_positive_mask'][i])]+[x[i,j:j+8].sum() for x in [*[d[:,:,k] for k in names],u] for j in (0,8)])
(D/'stability.json').write_text(json.dumps(dict(stability=st,policies=pol,events=events),indent=2))
print('ok')
