from model11 import *
def b9(raw,sig):
    lock=read_json(D9/'lock.json')
    a,b=lock['params']['rare']
    p=sigmoid(logits(raw,'rare')*a+b)
    return choose(fields(sig,p),lock['methods']['bo']['w']),p
def evidence(pred):
    d=pred[:,:,1]-pred[:,:,0]
    return np.stack([6*d[:,:,0],12*d[:,:,1]+6*d[:,:,2],-8*d[:,:,3],-12*d[:,:,4]-d[:,:,5]-d[:,:,6]-8*d[:,:,7]],-1)
def gate(m,e,w):
    score=e@np.array([1,*w[:3]])
    return m&(score.mean(0)-w[3]*score.std(0)>w[4])
def search11(m,e,ix,y,method):
    b=evaluate(y,ix,m)
    rng=np.random.default_rng(11171)
    X=rng.random((24,5));records=[]
    for j in range(120):
        if j>=24:
            u=rng.random((512,5))
            k=bo7.acquisition(X,np.stack([robust(r) for r in records]),u,rng).argmax() if method=='bo' else 0
            X=np.vstack([X,u[k]])
        w=X[j]*[2,2,2,1.5,.08]+[.25,.2,.1,0,0]
        v=gate(m,e,w)
        records.append(dict(**evaluate(y,ix,v),w=w.tolist()))
    good=[i for i,r in enumerate(records) if ok(r,b) and r['n']<=b['n']-10]
    valid=good or [i for i,r in enumerate(records) if r['n']>=.75*b['n']] or list(range(120))
    s=np.stack([robust(r) for r in records])
    s=(s-s.mean(0))/s.std(0).clip(1)
    best=max(valid,key=lambda i:s[i].min()+.1*s[i].sum())
    return dict(base=b,records=records,w=records[best]['w'],best=best,feasible=len(good))
def main():
    setup8()
    assert not (D11/'lock.json').exists()
    nodes,ix,y=load8('selection')
    _,_,ctx=inputs(None,device)
    m,_=b9(old.project(nodes,ctx,False),signals(nodes,ctx))
    e=evidence(predict11(nodes,ctx))
    results={}
    s=ix<6144
    for method in ['bo','random']:
        res=search11(m[s],e[:,s],ix[s],y[:6144],method)
        def test(v):return evaluate(y[6144:],ix[~s]-6144,v[~s])
        val=test(gate(m,e,res['w']));b=test(m)
        results[method]=dict(**res,transfer=val,reference=b,passed=bool(res['feasible'] and ok(val,b)))
        print(method,res['feasible'],res['records'][res['best']],val,b,flush=True)
    atomic_json(D11/'lock.json',dict(code=digest(Path(__file__)),fit=digest(D11/'trained.json'),methods=results,selected='bo' if results['bo']['passed'] else 'branch9',primary='bo vs branch9',promotion=False))
if __name__=='__main__':main()
