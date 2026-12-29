from model17 import *
from generate20 import D
from pdh_v2.game.wall import Wall
import random
def opening(seed,seat):
    w=list(range(136));random.Random(seed).shuffle(w)
    return tuple(sorted(t//4 for t in Wall(tuple(w)).deal(0)[seat]))
def historical():
    train=[];cal=[];test=[]
    for k in (8,9,10,11):
        folder=here/('fresh' if k==8 else f'fresh{k}')
        arr=np.load(here/f'branch{k}/paired.npz')['y']
        for p in sorted((folder/'validation').glob('shard-*/parents.jsonl')):
            assert digest(p)==read_json(p.with_name('verified.json'))['sha']
            for line in p.open():
                a=json.loads(line);n=a['node']
                if n and 28<=n['left']<=54:
                    y=arr[a['id']]
                    assert np.array_equal(n['labels'],y[:,:3]) and a['phase']==1
                    n['seed']=a['seed']
                    (cal if k==11 else train).append((n,y))
    for folder in [here/'natural18',here/'branch19',D]:
        if folder!=D:
            assert digest(folder/'y.npy')==read_json(folder/'audit.json')['sha']
            arr=np.load(folder/'y.npy')[:,0]
        count=0
        for proof in read_json(folder/'complete.json')['shards']:
            path=folder/'test'/str(proof['shard'])/'nodes.json'
            assert digest(path)==proof['nodes']
            for n in read_json(path)['roots']:
                assert n['id']==count
                if folder==D:test.append((n,None))
                else:train.append((n,arr[count]))
                count+=1
    assert (len(train),len(cal),len(test))==(12088,1972,4096)
    nodes=[n for n,y in train+cal+test]
    assert len({n['seed'] for n in nodes})==len(nodes)
    assert len({opening(n['seed'],n['seat']) for n in nodes})==len(nodes)
    for n in nodes:n['labels']=[[0]*3]*2
    return nodes,np.stack([y for n,y in train+cal]),len(train)
def t(a):return torch.as_tensor(np.asarray(a),device=device,dtype=torch.float32)
def encode20(nodes):
    _,_,ctx=inputs(None,device)
    with torch.no_grad():x=features12(nodes,ctx)
    h=t([n['obs'][:34] for n in nodes])*4
    a=t([n['actions'] for n in nodes])
    c=a[:,:,7:41]*4
    copies=(h[:,None]*c).sum(-1)
    assert (copies>=1).all() and (c.sum(2)==1).all()
    dup=copies>=2
    pub=t([n['obs'][68:476] for n in nodes]).reshape(-1,4,3,34)*4
    disc=(pub[:,:,0].sum(1)[:,None]*c).sum(-1)
    pot=a[:,:,46:54].amax(-1)
    protect=(dup[:,1]<=dup[:,0])&(pot[:,1]>=pot[:,0]-.05)&(a[:,1,66:70]<=a[:,0,66:70]).all(1)
    x=torch.cat([x,torch.stack([copies,dup.float(),disc,(copies+disc>=3).float(),pot],2)],2)
    return x,protect
def oldrisk(x):
    old=read_json(here/'branch19/lock.json')
    baseline=[]
    for f,sha in sorted(old['weights'].items()):
        file=here/'branch19'/f
        assert digest(file)==sha
        ck=torch.load(file,map_location=device,weights_only=True)
        net=nn.Sequential(nn.Linear(x.size(2),48),nn.SiLU(),nn.Dropout(.25),nn.Linear(48,2)).to(device)
        net.load_state_dict(ck['model']);net.eval()
        with torch.no_grad():baseline.append(net(((x-ck['mu'])/ck['sd']).clamp(-4,4)))
    return (t(old['prior']).logit()+old['scale']*torch.stack(baseline).mean(0)[:,:,0]).sigmoid()
def fit():
    setup8()
    assert not (D/'lock.json').exists()
    plan=read_json(D/'plan.json')
    assert plan['protocol']==digest(here/'literature20.md') and plan['lock']==digest(here/'branch19/lock.json')
    nodes,data,cut=historical()
    end=len(data)
    x,protect=encode20(nodes)
    feed=oldrisk(x[end:])
    mu=x[:cut].mean((0,1));sd=x[:cut].std((0,1)).clamp_min(.001)
    x=((x-mu)/sd).clamp(-4,4)
    y=t(data)
    principal=y[:,:,3]
    event=(principal>0).float()
    high=y[:,:,22]
    # For action a, winning high while the other candidate misses the threshold.
    unique=high*(1-high.flip(1))
    weights={};meta={}
    def train(name,target,amount=False):
        mask=event[:cut].bool() if amount else torch.ones_like(event[:cut],dtype=torch.bool)
        avg=target[:cut][mask].mean()
        pred=[]
        for seed in range(201,206):
            torch.manual_seed(seed)
            net=nn.Sequential(nn.Linear(x.size(2),32),nn.SiLU(),nn.Dropout(.25),nn.Linear(32,1)).to(device)
            opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.05)
            for j in range(80):
                if j%20==0:guard()
                raw=net(x[:cut]).squeeze(-1)[mask]
                label=target[:cut][mask]
                if amount:loss=fn.smooth_l1_loss(raw,label/avg-1)
                else:loss=fn.binary_cross_entropy_with_logits(raw+avg.logit(),.95*label+.05*avg)
                opt.zero_grad();loss.backward();opt.step()
            net.eval()
            with torch.no_grad():pred.append(net(x[cut:]).squeeze(-1))
            f=D/f'{name}-{seed}.pt'
            torch.save(dict(model=net.state_dict(),mu=mu,sd=sd),f);weights[f.name]=digest(f)
        raw=torch.stack(pred).mean(0)
        scale=torch.arange(0,2.01,.05,device=device)[:,None,None]
        valid=event[cut:].bool() if amount else torch.ones_like(event[cut:],dtype=torch.bool)
        v=raw[:end-cut]
        def transform(u):return avg*(1+u).clamp(.25,4) if amount else (avg.logit()+u).sigmoid()
        err=((transform(v*scale)-target[cut:])**2)[:,valid].mean(1)
        best=scale[err.argmin()].item()
        meta[name]=dict(prior=avg.item(),scale=best,events=int((target[:cut]>0).sum()),cal_base=err[0].item(),cal=err.min().item())
        return transform(raw*best),transform(raw)
    e,raw_e=train('direct',event)
    mag,raw_mag=train('severity',principal,True)
    h,raw_h=train('unique_high',unique)
    m=end-cut
    threshold=torch.quantile(h[:m,0],.75)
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
    lock=dict(weights=weights,meta=meta,train=cut,cal=m,test=len(nodes)-end,threshold=threshold.item(),gpu=torch.cuda.get_device_name(),decision=digest(D/'decision.npz'),code=digest(Path(__file__)),analysis=digest(here/'effect20.py'),eligible=int(eligible.sum()),pre=int(pre.sum()))
    atomic_json(D/'lock.json',lock);print(meta,lock['eligible'])
if __name__=='__main__':fit()
