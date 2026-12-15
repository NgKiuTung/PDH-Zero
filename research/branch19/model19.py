from model17 import *
from generate19 import D
def fit():
    setup8()
    assert not (D/'lock.json').exists()
    nodes,ds,cal=prior_data()
    y=[]
    for k in (8,9,10,11):
        folder=here/('fresh' if k==8 else f'fresh{k}')
        arr=np.load(here/f'branch{k}/paired.npz')['y']
        for p in sorted((folder/'validation').glob('shard-*/parents.jsonl')):
            for line in p.open():
                a=json.loads(line);n=a['node']
                if n and 28<=n['left']<=54:
                    assert nodes[len(y)]['obs']==n['obs']
                    y.append(arr[a['id']])
    cut=len(ds);end=len(nodes)
    assert np.allclose(diff15(np.array(y)[:,None]),np.concatenate([np.array(ds),cal]))
    test=[n for i in range(256) for n in read_json(D/'test'/str(i)/'nodes.json')['roots']]
    for i,n in enumerate(test):
        assert n['id']==i
        n['labels']=[[0]*3]*2
    nodes+=test
    def t(a):return torch.as_tensor(np.asarray(a),device=device,dtype=torch.float32)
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
    old=read_json(here/'branch18/lock.json')
    assert digest(here/'branch18/lock.json')==read_json(D/'plan.json')['lock']
    assert digest(here/'literature19.md')==read_json(D/'plan.json')['protocol']
    baseline=[]
    for f,sha in sorted(old['weights'].items()):
        file=here/'branch18'/f
        assert digest(file)==sha
        ck=torch.load(file,map_location=device,weights_only=True)
        net=nn.Sequential(nn.Linear(x.size(2),48),nn.SiLU(),nn.Dropout(.25),nn.Linear(48,2)).to(device)
        net.load_state_dict(ck['model']);net.eval()
        with torch.no_grad():baseline.append(net(((x[end:]-ck['mu'])/ck['sd']).clamp(-4,4)))
    bz=torch.stack(baseline).mean(0)
    bp=(t(old['prior']).logit()+old['scale']*bz[:,:,0]).sigmoid()
    br=bz[:,1,1]-bz[:,0,1]
    mu=x[:cut].mean((0,1));sd=x[:cut].std((0,1)).clamp_min(.001)
    x=((x-mu)/sd).clamp(-4,4)
    y=t(y);feed=y[:,:,8];prior=feed[:cut].mean()
    u=y[:,:,20]-y[:,:,3]+6*y[:,:,22]+2*y[:,:,7]-6*y[:,:,9]
    delta=u[:cut,1]-u[:cut,0]
    df=feed[:cut,1]-feed[:cut,0]
    active=df!=0
    preds=[];weights={}
    for seed in [181,182,183,184,185]:
        torch.manual_seed(seed)
        net=nn.Sequential(nn.Linear(x.size(2),48),nn.SiLU(),nn.Dropout(.25),nn.Linear(48,2)).to(device)
        opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.05)
        for j in range(100):
            if j%20==0:guard()
            z=net(x[:cut])
            p=z[:,:,0]+prior.logit()
            rank=z[:,1,1]-z[:,0,1]
            loss=fn.binary_cross_entropy_with_logits(p,feed[:cut])+.15*(fn.softplus(-delta.sign()*rank)*delta.abs().clamp_max(12)).mean()
            signed=(p[:,1]-p[:,0])*df
            loss=loss+.08*fn.softplus(-signed[active]).mean()
            opt.zero_grad();loss.backward();opt.step()
        net.eval()
        with torch.no_grad():preds.append(net(x[cut:]))
        f=D/f'rank{seed}.pt'
        torch.save(dict(model=net.state_dict(),mu=mu,sd=sd),f);weights[f.name]=digest(f)
    z=torch.stack(preds).mean(0)
    grid=torch.arange(0,2.01,.05,device=device)
    raw=z[:,:,0];m=end-cut
    err=((prior.logit()+grid[:,None,None]*raw[:m]).sigmoid()-feed[cut:]).square().mean((1,2))
    scale=grid[err.argmin()]
    prob=(prior.logit()+scale*raw[m:]).sigmoid()
    rank=z[m:,1,1]-z[m:,0,1]
    lower=prob[:,1]<prob[:,0]
    mask=lower&(rank>0)&protect[end:]
    np.savez(D/'decision.npz',**{k:v.cpu().numpy() for k,v in dict(old=bp,old_rank=br,prob=prob,rank=rank,lower=lower,mask=mask,protect=protect[end:],dup=dup[end:]).items()})
    lock=dict(changed=int(active.sum()),analysis=digest(here/"effect19.py"),prior=float(prior),scale=float(scale),cal_base=float(err[0]),cal=float(err.min()),train=cut,validation=m,weights=weights,gpu=torch.cuda.get_device_name(),code=digest(Path(__file__)),decision=digest(D/'decision.npz'),plan=digest(here/'literature19.md'))
    atomic_json(D/'lock.json',lock);print(lock)
if __name__=='__main__':fit()
