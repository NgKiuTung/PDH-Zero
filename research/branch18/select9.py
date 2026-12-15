from model9 import *
def sigmoid(x):
    return 1/(1+np.exp(-x.clip(-35,35)))
def calibrate(x,y):
    x=x.reshape(-1,10);y=y.reshape(-1,10)
    center=x.mean(0);x=x-center
    a=np.ones(10);b=np.log((y.sum(0)+.5)/(len(y)-y.sum(0)+.5))
    for _ in range(40):
        p=sigmoid(a*x+b)
        h=p*(1-p)
        a=np.clip(a-(((p-y)*x).sum(0)+4*(a-1))/((h*x*x).sum(0)+4),0,3)
        p=sigmoid(a*x+b)
        b-=np.clip((p.sum(0)-y.sum(0)+sigmoid(b)-.5)/((p*(1-p)).sum(0)+.25),-1,1)
    return np.stack([a,b-center*a]).tolist()
def fields(sig,p):
    _,x,_,_=sig
    w=read_json(D8/'lock.json')['methods']['bo']['w']
    base=(x@np.array(w)>0)&(x[:,:3]>=0).all(1)
    d=p[:,1]-p[:,0]
    return base,np.column_stack([x[:,0],x[:,1],12*d[:,1]+6*d[:,2],6*d[:,0],-8*d[:,3],-12*d[:,4]-d[:,5],-12*p[:,0,1]])
def choose(f,w):
    return f[0]&(f[1]@np.array(w)>0)
def search(f,ix,y,mode):
    rng=np.random.default_rng(9047)
    X=rng.random((24,6));records=[]
    for i in range(120):
        if i>=24:
            u=rng.random((512,6))
            j=bo7.acquisition(X,np.stack([robust(r) for r in records]),u,rng).argmax() if mode=='bo' else 0
            X=np.vstack([X,u[j]])
        w=np.r_[1,X[i]*[2,4,2,2,3,1]+[.3,.25,0,.1,.1,.03]]
        records.append(dict(**bo7.metrics(y,ix,choose(f,w)),w=w.tolist()))
    scores=np.stack([robust(r) for r in records])
    scores=(scores-scores.mean(0))/scores.std(0).clip(1)
    good=[i for i,r in enumerate(records) if bo7.acceptable(r) and r['n']>=80]
    valid=good or [i for i,r in enumerate(records) if r['n']>=80] or list(range(120))
    best=max(valid,key=lambda i:scores[i].min()+.1*scores[i].sum())
    return dict(records=records,w=records[best]['w'],best=best,feasible=len(good))
def main():
    setup8()
    assert not (D9/'lock.json').exists()
    nodes,ix,y=load8('selection')
    _,_,ctx=inputs(None,device)
    raw=old.project(nodes,ctx,False)
    sig=signals(nodes,ctx)
    c=ix<2048;s=(~c)&(ix<6144);t=ix>=6144
    params={};results={}
    for mode in ['rare','uniform']:
        x=logits(raw,mode)
        a,b=calibrate(x[c],targets(y[ix[c]]))
        params[mode]=[a,b]
        f=fields(sig,sigmoid(x*a+b))
        for method in (['bo','random'] if mode=='rare' else ['bo']):
            name=method if mode=='rare' else mode
            res=search(tuple(k[s] for k in f),ix[s]-2048,y[2048:6144],method)
            val=bo7.metrics(y[6144:],ix[t]-6144,choose(f,res['w'])[t])
            results[name]=dict(**res,transfer=val,ok=bool(res['feasible'] and bo7.acceptable(val)))
            print(name,res['feasible'],res['records'][res['best']],val,flush=True)
    atomic_json(D9/'lock.json',dict(code=digest(Path(__file__)),fit=digest(D9/'trained.json'),params=params,methods=results,primary='bo',selected='bo' if results['bo']['ok'] else 'baseline',split=[2048,4096,2048],promotion=False))
if __name__=='__main__':main()
