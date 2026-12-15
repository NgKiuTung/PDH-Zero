from model16 import *
from generate17 import D
def prior_data():
    nodes=[];ds=[];seen=set()
    for k in (8,9,10,11):
        path=here/('fresh' if k==8 else f'fresh{k}')
        y=np.load(here/f'branch{k}/paired.npz')['y']
        for path0 in sorted((path/'validation').glob('shard-*/parents.jsonl')):
            assert digest(path0)==read_json(path0.with_name('verified.json'))['sha']
            for line in path0.open():
                r=json.loads(line);n=r['node']
                if n is None or not 28<=n['left']<=54:continue
                assert r['seed'] not in seen and r['phase']==1
                seen.add(r['seed'])
                v=y[r['id']]
                assert np.array_equal(v[:,:3],n['labels'])
                n['labels']=[[0]*3,[0]*3]
                nodes.append(n);ds.append(diff15(v[None,None])[0])
        if k==10:cut=len(nodes)
    return nodes,ds[:cut],np.stack(ds[cut:])
def fit15():
    setup8()
    assert not (D/'lock.json').exists()
    nodes,ds,cal=prior_data()
    _,_,ctx=inputs(None,device)
    cut=len(ds)
    x=features12(nodes,ctx)
    mu=x[:cut].mean((0,1));sd=x[:cut].std((0,1)).clamp_min(.001)
    z=((x-mu)/sd).clamp(-4,4);train=z[:cut]
    def gpu(a):return torch.as_tensor(np.asarray(a),dtype=torch.float32,device=device)
    n=gpu([[len(d)] for d in ds])
    pos=gpu([(d>0).sum(0) for d in ds]);neg=gpu([(d<0).sum(0) for d in ds])
    hits=pos+neg;prior=hits.sum(0)/n.sum()
    mag=gpu([abs(d).sum(0) for d in ds]).sum(0)/hits.sum(0).clamp_min(1)
    target=gpu([d.mean(0) for d in ds])
    proofs={};params={}
    for mode in modes:
        pred=[]
        for seed in seeds:
            torch.manual_seed(seed);rng=np.random.default_rng(seed)
            net=network() if mode=='reg' else Factor(prior).to(device)
            opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.1)
            for j in range(120):
                if j%30==0:guard()
                opt.zero_grad(set_to_none=True)
                if mode=='reg':
                    a=net(train)
                    loss=fn.mse_loss(a[:,1]-a[:,0],target);loss.backward()
                else:
                    a,b=net(train)
                    k=0 if mode=='plain' else 4
                    rate=(hits+k*prior)/(n+k)
                    direction=(pos+k*.5)/(hits+k).clamp_min(1)
                    per=fn.binary_cross_entropy_with_logits(a,rate,reduction='none').mean(0)
                    per+=.1*(fn.binary_cross_entropy_with_logits(b,direction,reduction='none')*hits).sum(0)/hits.sum(0).clamp_min(1)
                    update(net,[per[g].sum() for g in groups],mode=='pc',rng)
                opt.step()
            f=D/f'{mode}{seed}.pt'
            torch.save(dict(state=net.cpu().state_dict(),mu=mu.cpu(),sd=sd.cpu()),f)
            proofs[f.name]=digest(f)
            if mode!='reg':
                with torch.no_grad():
                    net.to(device).eval()
                    a,b=net(z[cut:]);u,v=net(z[cut:].flip(1))
                    assert torch.allclose(a,u,atol=1e-5) and torch.allclose(b,-v,atol=1e-5)
                    pred.append(torch.stack([a,b]).cpu().numpy())
        if mode!='reg':
            a,b=np.mean(pred,0).astype(float)
            event=(cal!=0).sum(1);positive=(cal>0).sum(1)
            grid=np.linspace(0,2,81)[:,None,None]
            center=prior.logit().cpu().numpy()
            l=center+grid*(a-center)
            event_loss=(1*np.logaddexp(0,l)-event*l).sum(1)
            direction_loss=(event*np.logaddexp(0,b*grid)-positive*b*grid).sum(1)
            params[mode]=[grid[:,0,0][q.argmin(0)].tolist() for q in [event_loss,direction_loss]]
        print(mode,params.get(mode),flush=True)
    atomic_json(D/'lock.json',dict(n=cut,cal=len(cal),train_mean=np.concatenate(ds).mean(0).tolist(),code=digest(Path(__file__)),validation=digest(here/'validate17.py'),weights=proofs,params=params,prior=prior.tolist(),magnitude=mag.tolist(),events=hits.sum(0).tolist(),cal_events=event.sum(0).tolist(),gpu=torch.cuda.get_device_name(),utility=[12,-8,6,2,-1,-6],primary='pc_cal vs zero paired MSE, fixed top96 and positive secondary'))
if __name__=='__main__':fit15()
