from train7 import *
import optimize6 as prior
def info(nodes,ctx,swap=False):
    pred=predict7(nodes,ctx,swap)
    avg=pred.mean(0)
    dif=avg[:,1]-avg[:,0]
    prev=prior.attributes(old.predict(nodes,ctx,'dynamic',swap),nodes)
    w=read_json(old.B/'selection-results/locked.json')['models']['dynamic_pso']['w']
    base=prior.decide(prev,w)
    gain,principal,win,direct,feed,link,high,loss,loss_high=dif.T
    uncertainty=np.std(np.diff(pred[:,:,:,0],axis=2)[:,:,0],axis=0)
    # Candidate utility is signed; absolute opportunity cost is entered separately.
    x=np.column_stack([gain,12*win,16*high,-principal,-8*direct,-10*link,
        -16*avg[:,0,8],-6*avg[:,0,7],-uncertainty,-np.array([v['gap'] for v in nodes])])
    assert np.isfinite(x).all()
    return x,base,avg
def policy(x,w,protect=True):
    a,b,c,d,e,f,g=w
    score=x@np.array([1,a,b,c,d,.4,e,f,.3,g])
    basic=(x[:,0]>-.1)&(x[:,1]>-.06)&(x[:,3]>-.15)
    if protect:
        return basic&(score>0)&(x[:,2]>=-.005)&(x[:,0]>=0)&(x[:,1]>=0)
    return basic&((score-e*x[:,6]-f*x[:,7]-b*x[:,2])>0)
def metrics(y,ix,m):
    a=y[:,0];v=a.copy();ids=ix[m];v[ids]=y[ids,1];d=v-a
    tail=max(1,int(np.ceil(len(y)*.05)))
    downside=float(np.sort(v[:,6])[:tail].mean()-np.sort(a[:,6])[:tail].mean())
    lost=(a[:,20]>=12)&(v[:,20]<12)
    return dict(n=int(m.sum()),delta=d.sum(0).tolist(),tail=downside,lost=int(lost.sum()),lost_value=int(a[lost,20].sum()))
def goals(r):
    d=r['delta']
    return np.array([d[20]+8*d[22]-.5*r['lost_value']+4*d[7],-d[3]-.25*d[1]-3*d[5]-2*d[9],d[6]+.25*d[0]+100*min(0,r['tail'])])
def acceptable(r):
    d=r['delta']
    return bool(d[20]>=0 and d[22]>=0 and d[3]<=0 and d[1]<=0 and d[6]>=0 and d[7]>=0 and d[0]>=0 and r['tail']>=0 and r['n']>=10)
def kernel(a,b):
    dist=np.sqrt(((a[:,None]-b[None])**2).sum(2))/.7
    l=np.sqrt(5)*dist
    return (1+l+l*l/3)*np.exp(-l)
def acquisition(X,Y,U,rng):
    # Independent Matérn-5/2 GPs, randomized augmented Chebyshev scalarization and UCB.
    norm=(Y-Y.mean(0))/Y.std(0).clip(1)
    chol=np.linalg.cholesky(kernel(X,X)+.06*np.eye(len(X)))
    k=kernel(X,U)
    v=np.linalg.solve(chol,k)
    mu=v.T@np.linalg.solve(chol,norm)
    sigma=np.sqrt((1-(v*v).sum(0)).clip(1e-8))
    w=rng.dirichlet([2,2,2])
    optimistic=mu+1.65*sigma[:,None]
    z=w*(optimistic-norm.max(0))
    return np.min(z,axis=1)+.05*z.sum(1)
def search(x,ix,y,method):
    rng=np.random.default_rng(7109)
    X=rng.random((24,7)); records=[]
    for j in range(120):
        if j>=24:
            if method=='bo':
                u=rng.random((768,7))
                pick=u[acquisition(X,np.stack([goals(r) for r in records]),u,rng).argmax()]
            else:pick=rng.random(7)
            X=np.vstack([X,pick])
        w=X[j]*[2,3,2.5,2,1,1,1]+[0,0,.5,0,0,0,0]
        r=metrics(y,ix,policy(x,w))
        records.append(dict(**r,w=w.tolist()))
    G=np.stack([goals(r) for r in records])
    feasible=[i for i,r in enumerate(records) if acceptable(r)]
    valid=feasible or [i for i,r in enumerate(records) if r['n']>=30] or list(range(len(records)))
    pareto=[i for i in valid if not ((G[valid]>=G[i]).all(1)&(G[valid]>G[i]).any(1)).any()]
    score=(G-G.mean(0))/G.std(0).clip(1)
    best=max(pareto,key=lambda i:float(score[i].min()+.1*score[i].sum()))
    return dict(records=records,pareto=pareto,feasible=len(feasible),best=best,w=records[best]['w'])
def main():
    initgpu()
    assert not (H/'lock.json').exists()
    atomic_json(H/'optimizer.json',dict(code=digest(Path(__file__)),algorithm='3 GP Matérn augmented Chebyshev UCB',budget=120,shared_initial=24,
        search=6144,check=2048,primary='bo',rule='both segments acceptable, otherwise baseline. Report all fixed diagnostic arms, no promotion'))
    nodes,ix,y=dataset('selection')
    _,_,ctx=r.inputs(P,device)
    x,base,_=info(nodes,ctx)
    first=ix<6144
    out={}
    for name in ['bo','random']:
        result=search(x[first],ix[first],y[:6144],name)
        a=result['records'][result['best']]
        b=metrics(y[6144:],ix[~first]-6144,policy(x[~first],result['w']))
        print(name,result['feasible'],a,b,flush=True)
        out[name]=dict(**result,transfer=b,accepted=acceptable(a) and acceptable(b))
    atomic_json(H/'lock.json',dict(arms=out,selected='bo' if out['bo']['accepted'] else 'baseline',code=digest(Path(__file__)),trained=digest(T/'done.json')))
if __name__=='__main__':main()
