from model21 import *
F=D
D=here/'confirm21'
def check():
    setup8()
    frozen=read_json(F/'lock.json')
    plan=read_json(D/'plan.json')
    assert plan['lock']==digest(F/'lock.json') and plan['protocol']==digest(here/'confirm21.md')
    assert digest(here/'model21.py')==frozen['code']['model21.py']
    assert digest(B/'lock.json')==read_json(F/'plan.json')['lock']
    L=read_json(B/'lock.json')
    prior,_,_=historical()
    seen={opening(n['seed'],n['seat']) for n in prior}
    del prior
    for folder in [here/'confirm20',F]:
        seen.update(opening(n['seed'],n['seat']) for n in read_nodes(folder))
    test=read_nodes(D)
    for i,n in enumerate(test):
        k=opening(n['seed'],n['seat'])
        assert k not in seen and (42<=n['left']<=54 if i<1024 else 28<=n['left']<=41)
        seen.add(k)
    assert len(test)==2048
    a,protect=encode20(test)
    end=0
    feed=oldrisk(a);event=load20(a,'direct',L);high=load20(a,'unique_high',L)
    benefit=(event[:,0]-event[:,1])*L['meta']['severity']['prior']
    safe=feed[:,0]-feed[:,1]
    valid=(benefit>0)&(safe>=0)&protect[end:]&(high[:,0]<=L['threshold'])
    series=[]
    for j in range(4):
        runs=[]
        for seed in range(211,216):
            f=F/f'time{j}-{seed}.pt'
            assert digest(f)==frozen['weights'][f.name]
            ck=torch.load(f,map_location=device,weights_only=True)
            net=nn.Sequential(nn.Linear(a.size(2),32),nn.SiLU(),nn.Dropout(.3),nn.Linear(32,1)).to(device)
            net.load_state_dict(ck['model']);net.eval()
            with torch.no_grad():runs.append(net(((a-ck['mu'])/ck['sd']).clamp(-4,4)).squeeze(-1).clamp(-4,4))
        series.append(torch.stack(runs).mean(0))
    raw=torch.stack(series,2)
    m=0
    avg=t(frozen['avg']);scales=t(frozen['scale'])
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
    visible=t([any(n['obs'][68+102*r+int(np.argmax(a[7:41]))]>0 for r in range(4) for a in n['actions']) for n in test]).bool()
    masks['visible']=masks['b21']&visible
    masks['matched']=torch.zeros_like(ok)
    for start in [0,1024]:
        ids=torch.where(masks['b21'][start:start+1024])[0]+start
        k=int(masks['visible'][ids].sum())
        masks['matched'][ids[score[ids].argsort(descending=True,stable=True)[:k]]]=True
    arrays=dict(cost=cost,rawcost=rawcost,feed=feed,high=high,event=event,valid=valid,online=ok,**masks)
    np.savez(D/'decision.npz',**{k:v.cpu().numpy() for k,v in arrays.items()})
    atomic_json(D/'lock.json',dict(parent=plan['lock'],decision=digest(D/'decision.npz'),strata=strata,code={f:digest(here/f) for f in ['confirm21.py','reaudit21.py','recheck21.py']}))
    print(strata,int(masks['visible'].sum()))
if __name__=='__main__':check()
