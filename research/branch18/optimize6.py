from fit6 import *
Q=B/'selection-results'
methods=('pso','random')
def attributes(pred,nodes):
    dif=pred[:,:,1]-pred[:,:,0]
    avg=dif.mean(0)
    inc,principal,share,win,liable,draw,link,route=avg[:,:8].T
    penalty=(dif[:,:,0]-dif[:,:,1]-dif[:,:,2]).std(0)
    gap=np.array([node['gap'] for node in nodes])
    # Inference uses predicted effects only. No wall, payment or hidden label.
    x=np.stack([inc,-principal,-share,win*12,-liable*8,-link*12,-route,-penalty,-gap,-np.ones(len(inc))],1)
    return x
def convert(z):
    return np.array([1,.5,0,0,0,0,0,0,0,0])+z*np.array([0,2.5,1,2,2,2,1,1,1,.3])
def allowed(x):
    return (x[:,0]>=-.25)&(x[:,3]>=-.12)&(x[:,1]>=-.1)
def decide(x,w):
    return allowed(x)&(x@np.array(w)>0)
def totals(a):
    return dict(total=a.sum(0).tolist(),tail=float(np.sort(a[:,6])[:int(np.ceil(len(a)*.05))].mean()))
def score(y,ix,mask):
    a=y[:,0];v=a.copy();chosen=ix[mask];v[chosen]=y[chosen,1]
    d=v-a
    c=totals(v);c.update(delta=d.sum(0).tolist(),flips=len(chosen),tail_delta=c['tail']-totals(a)['tail'])
    return c
def search(x,y,idx,mode,seed):
    rng=np.random.default_rng(seed);n=48
    z=rng.random((n,10));v=np.zeros_like(z);personal=z.copy();best=np.full(n,-np.inf)
    tx=torch.tensor(x,device=gpu)
    ok=torch.tensor(allowed(x),device=gpu)
    d=y[:,1]-y[:,0]
    tail=np.maximum(-y[:,1,6]-16,0)-np.maximum(-y[:,0,6]-16,0)
    folds=np.eye(4)[(idx//4)%4]
    blocks=(d[:,6]-2*d[:,3]+8*d[:,7])[:,None]*folds
    target=torch.tensor(np.column_stack([d[:,[0,1,3,5,6,7,9]],tail,blocks]),device=gpu,dtype=torch.float64)
    trace=[]
    for step in range(32):
        if step%8==0:guard()
        m=((torch.tensor(convert(z),device=gpu)@tx.T>0)&ok).double()
        val=m@target
        inc,direct,principal,hands,net,wins,linked,excess=val[:,:8].T
        size=m.sum(1)
        obj=net+.5*inc+8*wins-2*principal-.5*direct-4*hands-4*linked-.5*excess-val[:,8:].std(1,unbiased=False)
        violation=principal.relu()+direct.relu()+(-inc).relu()+(-net).relu()+(-wins).relu()*10+excess.relu()
        violation+=(.01*len(idx)-size).relu()+(size-.25*len(idx)).relu()
        result=(obj-5*violation).cpu().numpy()
        better=result>best
        personal[better]=z[better];best[better]=result[better]
        winner=personal[best.argmax()].copy()
        trace.append(float(best.max()))
        if mode=='pso':
            v=.68*v+1.45*rng.random(z.shape)*(personal-z)+1.45*rng.random(z.shape)*(winner-z)
            z=np.clip(z+v.clip(-.25,.25),0,1)
        else:z=rng.random(z.shape)
    return dict(w=convert(winner).tolist(),trace=trace)
def accept(a):
    d=a['delta']
    return bool(d[3]<0 and d[1]<=0 and d[0]>=0 and d[6]>=0 and d[7]>=0 and a['tail_delta']>=0)
def main():
    prepare_gpu()
    Q.mkdir()
    atomic_json(Q/'plan.json',dict(code=digest(Path(__file__)),train=digest(E/'done.json'),
        selection='first 6144 search, final 2048 transfer check; report both and lock original candidates. if failed keep baseline',
        main='dynamic PSO aggregate average of 3 independent coefficient vectors',
        comparisons=['same-budget random','static trained','swap','without supply terms'],
        approval='strict principal improvement, no increase direct, no drop in income net wins or lower-tail 5% on each selection segment; no automatic promotion'))
    nodes,ix,y=load_split('selection')
    _,_,ctx=r.inputs(P,gpu)
    out={}
    for arm in arms:
        pred=predict(nodes,ctx,arm)
        x=attributes(pred,nodes)
        first=ix<6144
        for method in methods if arm=='dynamic' else ['pso']:
            name=arm+'_'+method
            runs=[search(x[first],y[ix[first]],ix[first],method,s) for s in [6101,6102,6103]]
            w=np.mean([a['w'] for a in runs],0)
            m=decide(x,w)
            a=score(y[:6144],ix[first],m[first])
            b=score(y[6144:],ix[~first]-6144,m[~first])
            out[name]=dict(w=w.tolist(),runs=runs,search=a,transfer=b,passed=accept(a) and accept(b))
            print(name,a['delta'][:10],b['delta'][:10],out[name]['passed'],flush=True)
    guard()
    atomic_json(Q/'locked.json',dict(models=out,plan=digest(Q/'plan.json'),selected='dynamic_pso' if out['dynamic_pso']['passed'] else 'baseline'))
if __name__=='__main__':main()
