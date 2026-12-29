from pathlib import Path
import hashlib,numpy as np,json,csv
D=Path(__file__).resolve().parent/'branch21'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
lock=read(D/'lock.json')
assert lock['code']['effect21.py']==sha(Path(__file__)) and sha(D/'decision.npz')==lock['decision']
assert read(D/'audit.json')['sha']==sha(D/'y.npy')
z=np.load(D/'decision.npz')
y=np.load(D/'y.npy').astype(float)
assert y.shape==(2048,3,4,30) and np.array_equal(y[:,:,:,23:].sum(-1),y[:,:,:,3])
assert np.array_equal(y[:,:,:,0]-y[:,:,:,1]-y[:,:,:,2],y[:,:,:,6])
nodes=[n for j in range(128) for n in read(D/'test'/str(j)/'nodes.json')['roots']]
tr=np.array([n['trigger'] for n in nodes]).reshape(2048,3,2)>=0
u,v,w,x=[y[:,:,i] for i in range(4)]
a=w-u;b=v-u;c=x-w;interaction=c-b
assert (b[~tr[:,:,0]]==0).all() and (c[~tr[:,:,1]]==0).all()
rng=np.random.default_rng(2125)
def ci(g):
    # Stratified bootstrap, identical to sampling nodes with replacement within halves.
    means=[]
    for q in np.split(g,2):
        vals,count=np.unique(q,return_counts=True)
        means.append((rng.multinomial(len(q),count/len(q),size=10000)@vals)/len(q))
    return np.quantile(np.mean(means,0),[.025,.975]).tolist()
def stats(g):
    h=g.sum((0,1));per=g.mean(1)
    delayed=per[:,3]-per[:,23]
    return dict(total=h.tolist(),later=h[3]-h[23],early=g[:1024].sum((0,1)).tolist(),late=g[1024:].sum((0,1)).tolist(),original=g[:,0].sum(0).tolist(),
        ci100={k:ci(100*per[:,k]) for k in [3,23,22,8,20]}|{'later':ci(100*delayed)},positive_histories=int((delayed>0).sum()),negative_histories=int((delayed<0).sum()))
def policy(g):
    return dict(**stats(g),high_lost=int((g[:,:,22]<0).sum()),high_added=int((g[:,:,22]>0).sum()),feed_avoided=int((g[:,0,8]<0).sum()),feed_added=int((g[:,0,8]>0).sum()),
        principal_saved=-g[:,:,3].clip(max=0).sum(),principal_incurred=g[:,:,3].clip(min=0).sum())
out=dict(base=u.sum((0,1)).tolist(),trigger=tr.sum((0,1)).tolist(),policies={},factorial={})
for k in ['b19','b20','b21','raw','online','valid']:
    m=z[k][:,None,None]
    g=a*m
    out['policies'][k]=dict(n=int(m.sum()),**policy(g),feed_changed_principal=g[:,:,3][g[:,:,8]!=0].sum())
    if k in ('b20','b21'):
        out['factorial'][k]=dict(after_first=policy(c*m),only_second=policy(b*m),both=policy((x-u)*m),interaction=stats(interaction*m),triggers=tr[z[k]].sum((0,1)).tolist())
out['all_second']=policy(b)
out['all_interaction']=stats(interaction)
out['primary']=stats(a*(z['b21'].astype(float)-z['b20'])[:,None,None])
out['overlap']=int((z['b21']&z['b20']).sum())
out['predictions']={}
target=np.stack([y[:,:,[0,2],23],y[:,:,[0,2],24:26].sum(-1),y[:,:,[0,2],26:29].sum(-1),y[:,:,[0,2],29]],-1).mean(1)
for j in [0,1,2,3,'later']:
    def take(q):return q[:,:,1:].sum(-1) if j=='later' else q[:,:,j]
    truth=take(target)
    pred=take(z['cost']).astype(float)
    gap=truth[:,1]-truth[:,0];score=pred[:,1]-pred[:,0]
    mse=((pred-truth)**2-(pred.mean(1,keepdims=True)-truth)**2).mean(1)
    out['predictions'][j]=dict(changed=int((gap!=0).sum()),correct=int((gap*score>0).sum()),ties=int(((gap!=0)&(score==0)).sum()),vs_pooled=mse.mean(),ci=ci(mse))
(D/'effects.json').write_text(json.dumps(out,indent=2))
with (D/'histories.csv').open('w',newline='') as f:
    wr=csv.writer(f);wr.writerow(['id','left','b19','b20','b21','online','late_pred_diff','trigger0','trigger1','current','next1','next2','next3','next4','next5plus','special','principal','high','earned','feed','follow_principal','interaction_principal'])
    for i,n in enumerate(nodes):
        wr.writerow([i,n['left'],*[int(z[k][i]) for k in ['b19','b20','b21','online']],float(z['cost'][i,1,1:].sum()-z['cost'][i,0,1:].sum()),*tr[i].sum(0),*a[i].sum(0)[[23,24,25,26,27,28,29,3,22,20]],a[i,0,8],c[i,:,3].sum(),interaction[i,:,3].sum()])
print(out['primary']['later'],out['primary']['ci100']['later'])
