from model11 import *
from generate16 import D,O,hidden,POS,wall_fingerprint
from pdh_v2.replay import HandTranscript,replay_hand
import gzip
seeds=[12007,12011,12037]
def data(split):
    if split=='test':assert (D/'lock.json').exists()
    plan=read_json(D/'plan.json')
    assert plan['code']==digest(here/'generate16.py')
    folder=D/split
    nodes=read_json(folder/'nodes.json')['roots']
    y=[];walls=set()
    size=4
    for i in range(len(nodes)//size):
        shard=i
        path=folder/f'{shard}.jsonl.gz'
        assert digest(path)==read_json(path.with_suffix('.json'))['sha']
        with gzip.open(path) as stream:
            for n in nodes[size*i:size*i+size]:
                group=[]
                for key in n['keys']:
                    wall=hidden(n['cards'],key)
                    fp=wall_fingerprint(wall)
                    assert fp in plan['walls'] and fp not in walls and sorted(wall)==list(range(136))
                    walls.add(fp);pair=[]
                    for j in range(2):
                        h=json.loads(next(stream));t=h['transcript'];a=t['actions'][0]
                        assert h['audit']['session_seed']==key and tuple(t['wall'])==wall
                        assert a['kind']=='DISCARD' and a['player']==0 and a['tiles'][0]//4==np.argmax(n['actions'][j][7:41])
                        assert sum(h['receipt'])==0
                        if len(group)==0 and n['id']%16==0:
                            replay_hand(HandTranscript.from_json(json.dumps(t).encode()))
                        row=measure(h,0,n)+train7.income(h,0)
                        assert row[0]==sum(row[20:22]) and row[6]==h['receipt'][0]
                        pair.append(row)
                    group.append(pair)
                y.append(group)
                n['labels']=[[0]*3,[0]*3]
            assert not stream.read()
    y=np.array(y)
    assert y.shape==(len(nodes),16,2,23)
    return nodes,y
def features12(nodes,ctx):
    # Frozen route features + discard type. Never use hidden cards, outcomes, ids or seeds.
    safe=[{k:n[k] for k in ['obs','actions','history','supply','labels','left']} for n in nodes]
    return torch.cat([project10(safe,ctx),torch.tensor([[a[7:41] for a in n['actions']] for n in safe],device=device,dtype=torch.float32)],2)
def network():
    return nn.Sequential(nn.Linear(125,48),nn.SiLU(),nn.Linear(48,6)).to(device)
cols=[20,3,22,7,8,9]
scales=np.array([12,8,1,1,1,1])
groups=[[0,2,3],[1],[4,5]]
modes=['smooth','pc']
def diff15(y):return (y[:,:,1]-y[:,:,0])[:,:,cols]/scales
def prior_data():
    nodes=[];ds=[];seen=set()
    for number,split in [(12,'train'),(12,'test'),(13,'test'),(14,'test'),(15,'test'),(0,'test')]:
        folder=here/f'branch{number}' if number else here/'confirm15'
        a=read_json(folder/split/'nodes.json')['roots']
        y=np.load(folder/'train.npy') if split=='train' else np.load(folder/('results.npz' if number in [0,15] else 'paired.npz'))['y']
        assert len(a)==len(y)
        for n in a:
            key=tuple(sorted(c//4 for c in n['cards']))
            assert key not in seen
            seen.add(key);n['labels']=[[0]*3,[0]*3]
        nodes.extend(a);ds.extend(diff15(y))
    assert len(nodes)==2432
    return nodes,ds[:1920],np.stack(ds[1920:])
class Factor(nn.Module):
    def __init__(self,prior):
        super().__init__()
        self.shared=nn.Sequential(nn.Linear(125,48),nn.SiLU())
        self.event=nn.Linear(96,6)
        self.sign=nn.Linear(48,6,bias=False)
        self.event.bias.data.copy_(prior.logit())
    def forward(self,x):
        h=self.shared(x)
        d=h[:,1]-h[:,0]
        return self.event(torch.cat([h.mean(1),d.abs()],1)),self.sign(d)
def update(net,losses,project,rng):
    if not project:
        sum(losses).backward()
        return
    params=list(net.shared.parameters())
    grads=[torch.cat([g.flatten() for g in torch.autograd.grad(l,params,retain_graph=True)]) for l in losses]
    sum(losses).backward()
    fixed=[]
    for i,g in enumerate(grads):
        for j in rng.permutation(3):
            if i==j:continue
            v=grads[j]
            g=g-(g@v).clamp_max(0)/v.square().sum().clamp_min(1e-12)*v
        fixed.append(g)
    for par,g in zip(params,sum(fixed).split([p.numel() for p in params])):
        par.grad.copy_(g.view_as(par))
def fit15():
    setup8()
    assert not (D/'lock.json').exists()
    nodes,ds,cal=prior_data()
    _,_,ctx=inputs(None,device)
    x=features12(nodes,ctx)
    mu=x[:1920].mean((0,1));sd=x[:1920].std((0,1)).clamp_min(.001)
    z=((x-mu)/sd).clamp(-4,4);train=z[:1920]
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
                    a,b=net(z[1920:]);u,v=net(z[1920:].flip(1))
                    assert torch.allclose(a,u,atol=1e-5) and torch.allclose(b,-v,atol=1e-5)
                    pred.append(torch.stack([a,b]).cpu().numpy())
        if mode!='reg':
            a,b=np.mean(pred,0).astype(float)
            event=(cal!=0).sum(1);positive=(cal>0).sum(1)
            grid=np.linspace(0,2,81)[:,None,None]
            center=prior.logit().cpu().numpy()
            l=center+grid*(a-center)
            event_loss=(4*np.logaddexp(0,l)-event*l).sum(1)
            direction_loss=(event*np.logaddexp(0,b*grid)-positive*b*grid).sum(1)
            params[mode]=[grid[:,0,0][q.argmin(0)].tolist() for q in [event_loss,direction_loss]]
        print(mode,params.get(mode),flush=True)
    atomic_json(D/'lock.json',dict(code=digest(Path(__file__)),validation=digest(here/'validate16.py'),weights=proofs,params=params,prior=prior.tolist(),magnitude=mag.tolist(),events=hits.sum(0).tolist(),cal_events=event.sum(0).tolist(),gpu=torch.cuda.get_device_name(),utility=[12,-8,6,2,-1,-6],primary='pc_cal vs zero paired MSE, fixed top64 and positive secondary'))
if __name__=='__main__':fit15()
