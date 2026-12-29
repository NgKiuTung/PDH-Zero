import numpy as np,json,csv,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent/'confirm20'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_bytes())
lock=read(D/'lock.json')
assert sha(Path(__file__))==lock['analysis'] and sha(D/'decision.npz')==lock['decision']
assert sha(D/'y.npy')==read(D/'audit.json')['sha']
y=np.load(D/'y.npy')[:,0].astype(float)
assert y.shape==(4096,2,23)
d=y[:,1]-y[:,0];z=np.load(D/'decision.npz')
nodes=[n for j in range(256) for n in read(D/'test'/str(j)/'nodes.json')['roots']]
opened=np.array([any(sum(n['obs'][102+j*102:136+j*102])>0 for j in [1,2,3]) for n in nodes])
left=np.array([n['left'] for n in nodes])
rng=np.random.default_rng(2001)
def ci(x):
    x=np.asarray(x,dtype=float)
    if not len(x):return None
    # Equivalent multinomial resampling of the empirical distribution of node deltas.
    u,f=np.unique(x,return_counts=True)
    if len(u)<100:
        v=rng.multinomial(len(x),f/len(x),size=10000)@u/len(x)
    else:
        v=np.concatenate([x[rng.integers(len(x),size=(100,len(x)))].mean(1) for _ in range(100)])
    return np.quantile(v,[.025,.975]).tolist()
out=dict(baseline=y[:,0].sum(0).tolist(),predict={},policies={})
high=y[:,:,22];unique=high*(1-high[:,::-1])
for name,target,base in [('event',y[:,:,3]>0,lock['meta']['direct']['prior']),('cost',y[:,:,3],lock['meta']['direct']['prior']*lock['meta']['severity']['prior']),('high',unique,lock['meta']['unique_high']['prior']),('raw_cost',y[:,:,3],lock['meta']['direct']['prior']*lock['meta']['severity']['prior']),('raw_high',unique,lock['meta']['unique_high']['prior'])]:
    target=target.astype(float)
    a=((z[name]-target)**2).mean(1);b=((target-base)**2).mean(1)
    delta=target[:,1]-target[:,0];sign=np.sign(z[name][:,1]-z[name][:,0])*np.sign(delta)
    out['predict'][name]=dict(mse=a.mean(),constant=b.mean(),diff_ci=ci(a-b),changed=int((delta!=0).sum()),correct=int((sign>0).sum()),ties=int(((sign==0)&(delta!=0)).sum()))
def stats(m):
    a=d[m]
    return dict(n=len(a),delta=a.sum(0).tolist(),lost=int((a[:,22]<0).sum()),added=int((a[:,22]>0).sum()),saved=-a[:,3].clip(max=0).sum(),incurred=a[:,3].clip(min=0).sum(),prevented=int((a[:,8]<0).sum()),created=int((a[:,8]>0).sum()),less=int((a[:,3]<0).sum()),more=int((a[:,3]>0).sum()))
names=['online']+[f'{k}{b}' for b in [512,256] for k in ('main','nohigh','cost','b19','ref19','raw')]
for k in names:
    m=z[k]
    out['policies'][k]=stats(m)
    out['policies'][k]['ci100']={j:ci(100*d[:,j]*m) for j in [3,22,20,8]}
m=z['main512']
out['vs19']={j:ci(100*d[:,j]*(m.astype(float)-z['b19512'])) for j in [3,22,20,8]}
out['groups']={k:stats(m&mask) for k,mask in [('open',opened),('closed',~opened),('early',left>=42),('late',left<42),('avoid',d[:,8]<0),('create',d[:,8]>0),('same',d[:,8]==0)]}
with (D/'histories.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['id','left','opponent_meld','predicted_principal0','predicted_principal1','high_loss_prob','high_add_prob','feed0','feed1',*names,'principal','direct_horse','share','earned','high','feed','fed_win','net'])
    for i,n in enumerate(nodes):w.writerow([i,left[i],int(opened[i]),*z['cost'][i],*z['high'][i],*z['feed'][i],*[int(z[k][i]) for k in names],*d[i,[3,4,2,20,22,8,9,6]]])
(D/'effects.json').write_text(json.dumps(out,indent=2))
print(out['policies']['main512'])
