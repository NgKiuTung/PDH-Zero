from model20 import *
from labels21 import D,folders
B=here/'branch20'
def read_nodes(folder):
    arr=[]
    for p in read_json(folder/'complete.json')['shards']:
        f=folder/'test'/str(p['shard'])/'nodes.json'
        assert digest(f)==p['nodes']
        for n in read_json(f)['roots']:
            assert n['id']==len(arr)
            n['labels']=[[0]*3]*2
            arr.append(n)
    return arr
def load20(x,name,L):
    pred=[]
    for seed in range(201,206):
        f=B/f'{name}-{seed}.pt'
        assert digest(f)==L['weights'][f.name]
        ck=torch.load(f,map_location=device,weights_only=True)
        net=nn.Sequential(nn.Linear(x.size(2),32),nn.SiLU(),nn.Dropout(.25),nn.Linear(32,1)).to(device)
        net.load_state_dict(ck['model']);net.eval()
        with torch.no_grad():pred.append(net(((x-ck['mu'])/ck['sd']).clamp(-4,4)).squeeze(-1))
    raw=torch.stack(pred).mean(0)
    return (t(L['meta'][name]['prior']).logit()+raw*L['meta'][name]['scale']).sigmoid()
def fit():
    setup8()
    assert not (D/'lock.json').exists()
    plan=read_json(D/'plan.json')
    assert digest(B/'lock.json')==plan['lock'] and digest(here/'literature21.md')==plan['protocol']
    L=read_json(B/'lock.json')
    assert L['meta']['severity']['scale']==0
    previous,_,_=historical()
    seen={opening(n['seed'],n['seat']) for n in previous}
    del previous
    nodes=[];ys=[]
    for name in folders:
        group=read_nodes(here/name)
        if name=='confirm20':
            for n in group:
                k=opening(n['seed'],n['seat'])
                assert k not in seen
                seen.add(k)
        nodes.extend(group)
        ys.append(np.load(D/(name+'.npy')))
    cut=sum(map(len,ys[:-1]));end=len(nodes)
    test=read_nodes(D)
    for i,n in enumerate(test):
        k=opening(n['seed'],n['seat'])
        assert k not in seen and (42<=n['left']<=54 if i<1024 else 28<=n['left']<=41)
        seen.add(k)
    assert (cut,end,len(test))==(10240,14336,2048)
    # Project using the same feature code without continuation metadata.
    x,protect=encode20(nodes+test)
    a=x[end:]
    feed=oldrisk(a);event=load20(a,'direct',L);high=load20(a,'unique_high',L)
    benefit=(event[:,0]-event[:,1])*L['meta']['severity']['prior']
    safe=feed[:,0]-feed[:,1]
    valid=(benefit>0)&(safe>=0)&protect[end:]&(high[:,0]<=L['threshold'])
    y=t(np.concatenate(ys))
    target=torch.stack([y[:,:,0],y[:,:,1:3].sum(2),y[:,:,3:6].sum(2),y[:,:,6]],2)
    mu=x[:cut].mean((0,1));sd=x[:cut].std((0,1)).clamp_min(.001)
    x=((x-mu)/sd).clamp(-4,4)
    avg=target[:cut].mean((0,1))
    assert (avg>0).all()
    # Positive conditional means via Poisson quasi-likelihood, independent time heads.
    weights={};series=[]
    for j in range(4):
        runs=[]
        for seed in range(211,216):
            torch.manual_seed(seed)
            net=nn.Sequential(nn.Linear(x.size(2),32),nn.SiLU(),nn.Dropout(.3),nn.Linear(32,1)).to(device)
            opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.05)
            for it in range(80):
                if it%20==0:guard()
                logits=net(x[:cut]).squeeze(-1).clamp(-4,4)
                loss=(logits.exp()-target[:cut,:,j]*logits/avg[j]).mean()
                opt.zero_grad();loss.backward();opt.step()
            net.eval()
            with torch.no_grad():runs.append(net(x[cut:]).squeeze(-1).clamp(-4,4))
            f=D/f'time{j}-{seed}.pt'
            torch.save(dict(model=net.state_dict(),mu=mu,sd=sd),f);weights[f.name]=digest(f)
        series.append(torch.stack(runs).mean(0))
    raw=torch.stack(series,2)
    m=end-cut
    grid=torch.arange(0,1.51,.05,device=device)
    loss=((avg*(grid[:,None,None,None]*raw[:m]).exp()-target[cut:])**2).mean((1,2))
    scales=grid[loss.argmin(0)]
    cost=avg*(scales*raw[m:]).exp()
    rawcost=avg*raw[m:].exp()
    def later(c):return (c[:,0,1:]-c[:,1,1:]).sum(1)
    gain=later(cost);uncal=later(rawcost)
    fallback=bool((scales[1:]==0).all())
    score=benefit if fallback else gain
    ok=valid&(gain>=0)
    masks={k:torch.zeros_like(ok) for k in ['b19','b20','b21','raw']}
    strata=[]
    for start in [0,1024]:
        group=torch.zeros_like(ok);group[start:start+1024]=True
        k=min(64,int((ok&group).sum()),int(((safe>0)&group).sum()))
        strata.append([int((valid&group).sum()),int((ok&group).sum()),k])
        for name,can,val in [('b19',safe>0,safe),('b20',valid,benefit),('b21',ok,score),('raw',valid,uncal)]:
            ids=torch.where(group&can)[0]
            masks[name][ids[val[ids].argsort(descending=True,stable=True)[:k]]]=True
    arrays=dict(cost=cost,rawcost=rawcost,feed=feed,high=high,event=event,valid=valid,online=ok,**masks)
    np.savez(D/'decision.npz',**{k:v.cpu().numpy() for k,v in arrays.items()})
    lock=dict(train=cut,cal=m,gpu=torch.cuda.get_device_name(),avg=avg.tolist(),scale=scales.tolist(),fallback=fallback,strata=strata,weights=weights,cal_base=loss[0].tolist(),cal_fit=loss.min(0).values.tolist(),decision=digest(D/'decision.npz'),code={n:digest(here/n) for n in ['model21.py','labels21.py','audit21.py','effect21.py']},inputs={n:digest(D/(n+'.npy')) for n in folders})
    atomic_json(D/'lock.json',lock);print(lock['scale'],strata,fallback)
if __name__=='__main__':fit()
