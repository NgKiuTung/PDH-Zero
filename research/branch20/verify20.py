from model20 import *
import audit18
B=D
D=here/'confirm20'
audit18.D=D
def check():
    setup8()
    L=read_json(B/'lock.json')
    plan=read_json(D/'plan.json')
    assert plan['frozen']==digest(B/'lock.json') and plan['protocol']==digest(here/'confirm20.md')
    assert L['code']==digest(here/'model20.py') and plan['code']==digest(here/'repeat20.py')
    assert plan['lock']==digest(here/'branch19/lock.json')
    prior,_,_=historical()
    seen={opening(n['seed'],n['seat']) for n in prior}
    del prior
    nodes=[]
    proofs=read_json(D/'complete.json')['shards']
    for p in proofs:
        f=D/'test'/str(p['shard'])/'nodes.json'
        assert digest(f)==p['nodes']
        for n in read_json(f)['roots']:
            k=opening(n['seed'],n['seat'])
            assert k not in seen and n['id']==len(nodes)
            seen.add(k)
            n['labels']=[[0]*3]*2
            nodes.append(n)
    assert len(nodes)==4096
    x,protect=encode20(nodes)
    feed=oldrisk(x)
    def load(name):
        pred=[]
        for seed in range(201,206):
            file=B/f'{name}-{seed}.pt'
            assert digest(file)==L['weights'][file.name]
            ck=torch.load(file,map_location=device,weights_only=True)
            net=nn.Sequential(nn.Linear(x.size(2),32),nn.SiLU(),nn.Dropout(.25),nn.Linear(32,1)).to(device)
            net.load_state_dict(ck['model']);net.eval()
            with torch.no_grad():pred.append(net(((x-ck['mu'])/ck['sd']).clamp(-4,4)).squeeze(-1))
        raw=torch.stack(pred).mean(0)
        avg=t(L['meta'][name]['prior'])
        def transform(u):return avg*(1+u).clamp(.25,4) if name=='severity' else (avg.logit()+u).sigmoid()
        return transform(raw*L['meta'][name]['scale']),transform(raw)
    e,raw_e=load('direct')
    mag,raw_mag=load('severity')
    h,raw_h=load('unique_high')
    threshold=L['threshold']
    m=end=0
    cost=(e*mag)[m:]
    gain=cost[:,0]-cost[:,1]
    safer=feed[:,0]-feed[:,1]
    high_ok=h[m:,0]<=threshold
    pre=(gain>0)&(safer>=0)&protect[end:]
    eligible=pre&high_ok
    masks=dict(online=eligible)
    for budget in [512,256]:
        # Diagnostic only, even if calibration makes the primary policy abstain.
        for name,score in [('ref19',safer),('raw',(raw_e*raw_mag)[m:,0]-(raw_e*raw_mag)[m:,1])]:
            mask=torch.zeros_like(eligible)
            mask[score.argsort(descending=True,stable=True)[:budget]]=True
            masks[name+str(budget)]=mask
        k=min(budget,int(eligible.sum()),int((safer>0).sum()))
        for name,valid,score in [('main',eligible,gain),('nohigh',pre,gain),('cost',gain>0,gain),('b19',safer>0,safer)]:
            ids=torch.where(valid)[0]
            mask=torch.zeros_like(valid)
            mask[ids[score[ids].argsort(descending=True,stable=True)[:k]]]=True
            assert mask.sum()==k
            masks[f'{name}{budget}']=mask
    arrays=dict(feed=feed,cost=cost,event=e[m:],high=h[m:],raw_cost=(raw_e*raw_mag)[m:],raw_high=raw_h[m:],protect=protect[end:],pre=pre,**masks)
    np.savez(D/'decision.npz',**{k:v.cpu().numpy() for k,v in arrays.items()})
    atomic_json(D/'lock.json',dict(L,decision=digest(D/'decision.npz'),analysis=digest(here/'recheck20.py'),eligible=int(eligible.sum()),pre=int(pre.sum()),parent=plan['frozen']))
    walls=set();values=[]
    with ProcessPoolExecutor(5,mp_context=multiprocessing.get_context('spawn')) as pool:
        for hashes,ys in pool.map(audit18.inspect18,proofs):
            walls.update(hashes);values.extend(ys)
    y=np.array(values);assert y.shape==(4096,1,2,23)
    np.save(D/'y.npy',y)
    atomic_json(D/'audit.json',dict(sha=digest(D/'y.npy'),replayed=8192,exposures=sorted(walls)))
if __name__=='__main__':check()
