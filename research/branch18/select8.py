from model8 import *
def act(sign,w,feed=True):
    ref,x,_,x7=sign
    weights=np.array(w)
    if not feed:weights[4]=0
    margin=x@weights
    return ref&(margin>0)
def robust(r):
    d=r['delta']
    return np.array([d[20]+8*d[22]-r['lost_value']+4*d[7],-d[3]-.25*d[1]-3*d[5]-2*d[9],d[6]+.25*d[0]+100*min(0,r['tail'])])
def optimize(sign,ix,y,method):
    rng=np.random.default_rng(8123)
    X=rng.random((24,6));records=[]
    for j in range(120):
        if j>=24:
            if method=='bo':
                u=rng.random((768,6))
                pick=u[bo7.acquisition(X,np.stack([robust(r) for r in records]),u,rng).argmax()]
            else:pick=rng.random(6)
            X=np.vstack([X,pick])
        w=np.r_[1,X[j]*[2,3,2,1,1,.3]+[.5,.2,0,0,0,0]]
        m=act(sign,w)
        r=bo7.metrics(y,ix,m)
        records.append(dict(**r,w=w.tolist()))
    vals=np.stack([robust(r) for r in records])
    good=[i for i,r in enumerate(records) if bo7.acceptable(r) and r['n']>=60]
    pool=good or [i for i,r in enumerate(records) if r['n']>=60] or list(range(120))
    front=[i for i in pool if not ((vals[pool]>=vals[i]).all(1)&(vals[pool]>vals[i]).any(1)).any()]
    scores=(vals-vals.mean(0))/vals.std(0).clip(1)
    chosen=max(front,key=lambda i:scores[i].min()+.1*scores[i].sum())
    return dict(records=records,w=records[chosen]['w'],best=chosen,feasible=len(good),front=front)
def select():
    setup8()
    assert not (D8/'lock.json').exists()
    assert read_json(D8/'design.json')['code']==digest(here/'model8.py')
    nodes,ix,y=load8('selection')
    _,_,ctx=inputs(None,device)
    sig=signals(nodes,ctx)
    first=ix<6144
    result={}
    for method in ['bo','random']:
        res=optimize(tuple(v[first] for v in sig),ix[first],y[:6144],method)
        val=bo7.metrics(y[6144:],ix[~first]-6144,act(sig,res['w'])[~first])
        main=res['records'][res['best']]
        result[method]=dict(**res,transfer=val,ok=bool(res['feasible'] and bo7.acceptable(val)))
        print(method,res['feasible'],main,val,flush=True)
    atomic_json(D8/'lock.json',dict(methods=result,selected='bo' if result['bo']['ok'] else 'baseline',
        code=digest(Path(__file__)),fit=digest(D8/'trained.json'),diagnostics=['bo','random','no_feed','swap','branch7','standalone']))
if __name__=='__main__':select()
