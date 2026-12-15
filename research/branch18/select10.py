from model10 import *
def factors(sig,p):
    base=act(sig,read_json(D8/'lock.json')['methods']['bo']['w'])
    x=sig[1]
    pool=base|fields(sig,p)[0]
    d=p[:,1]-p[:,0]
    return base,pool,np.column_stack([x[:,0]+.25*x[:,1],6*d[:,0],12*p[:,1,1]+6*p[:,1,2],-12*p[:,0,1]-6*p[:,0,2],-8*d[:,3],-12*d[:,4]-d[:,5]-d[:,6]-8*d[:,7]])
def decide(f,w):
    base,pool,x=f
    margin=x@np.array(w[:6])
    return pool&(margin>np.where(base,-w[6],w[7]))
def evaluate(y,ix,m):
    r=bo7.metrics(y,ix,m)
    ids=ix[m]
    r['add']=int(((y[ids,0,20]<12)&(y[ids,1,20]>=12)).sum())
    return r
def ok(r,b):
    d=r['delta'];u=b['delta']
    return bool(.9*b['n']<=r['n']<=1.1*b['n'] and r['lost']<=b['lost'] and r['add']>=b['add']
        and all(d[i]>=u[i] for i in [7,20,6]) and all(d[i]<=u[i] for i in [1,3]) and r['tail']>=b['tail'])
def search10(f,ix,y,method):
    b=evaluate(y,ix,f[0])
    rng=np.random.default_rng(10067)
    X=rng.random((24,7));records=[]
    for i in range(120):
        if i>=24:
            u=rng.random((512,7))
            j=bo7.acquisition(X,np.stack([robust(r) for r in records]),u,rng).argmax() if method=='bo' else 0
            X=np.vstack([X,u[j]])
        w=np.r_[1,X[i]*[2,3,3,2,2,.25,.5]+[.2,.3,.3,.25,.1,0,.05]]
        m=decide(f,w)
        records.append(dict(**evaluate(y,ix,m),w=w.tolist(),changes=int((m!=f[0]).sum())))
    scores=np.stack([robust(r) for r in records])
    scores=(scores-scores.mean(0))/scores.std(0).clip(1)
    good=[i for i,r in enumerate(records) if ok(r,b) and r['changes']>=20]
    valid=good or [i for i,r in enumerate(records) if .9*b['n']<=r['n']<=1.1*b['n']] or list(range(120))
    best=max(valid,key=lambda i:scores[i].min()+.1*scores[i].sum())
    return dict(base=b,records=records,w=records[best]['w'],best=best,feasible=len(good))
def main():
    setup8()
    assert not (D10/'lock.json').exists()
    nodes,ix,y=load8('selection')
    _,_,ctx=inputs(None,device)
    f=factors(signals(nodes,ctx),predict10(nodes,ctx))
    s=ix<6144
    results={}
    for method in ['bo','random']:
        res=search10(tuple(k[s] for k in f),ix[s],y[:6144],method)
        def test(m):return evaluate(y[6144:],ix[~s]-6144,m[~s])
        val=test(decide(f,res['w']));b=test(f[0])
        results[method]=dict(**res,transfer=val,reference=b,passed=bool(res['feasible'] and ok(val,b)))
        print(method,res['feasible'],res['records'][res['best']],val,b,flush=True)
    atomic_json(D10/'lock.json',dict(code=digest(Path(__file__)),fit=digest(D10/'trained.json'),methods=results,selected='bo' if results['bo']['passed'] else 'branch8',primary='bo diagnostic vs branch8',promotion=False))
if __name__=='__main__':main()
