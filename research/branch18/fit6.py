"""Train only on train walls; selection and test encoded in separate downstream stages."""
from audit6 import *
from torch import nn
from torch.nn import functional as fn
from train4 import features
E=B/'fit'
gpu=torch.device('cuda:0')
seeds=(61231,61237,61241)
arms=('dynamic','prior')
def prepare_gpu():
    assert read_json(B/'complete.json')['parents']==read_json(L/'passed.json')['parents']==40960
    assert r.identity(P)==read_json(B/'plan-v2.json')['identity']
    free,total=torch.cuda.mem_get_info()
    assert free>11*2**30
    torch.cuda.set_per_process_memory_fraction(4096*2**20/total)
    torch.set_num_threads(1)
def guard():
    free,total=torch.cuda.mem_get_info()
    if free<6*2**30 or (B/'STOP').exists():raise RuntimeError('resource guard')
    with (B/'allocation.log').open('a') as f:
        print(time.time(),free,torch.cuda.max_memory_reserved(),file=f)
def load_split(split):
    meta=read_json(L/'passed.json')
    assert meta['columns']==COLS
    nodes=[];data=[]
    for proof in sorted((v for v in meta['shards'] if v['split']==split),key=lambda v:v['shard']):
        i=proof['shard']
        d=B/split/f'shard-{i:03}'
        f=L/f'{split}-{i:03}.npy'
        assert digest(f)==proof['hash'] and digest(d/'parents.jsonl')==read_json(d/'verified.json')['sha']
        mat=np.load(f)
        data.append(mat)
        for a,line in zip(mat,(d/'parents.jsonl').open(),strict=True):
            v=json.loads(line)
            assert (a[:4]==[v['id'],v['seat'],v['phase'],int(v['node'] is not None)]).all()
            if v['node']:nodes.append(v['node'])
    data=np.concatenate(data)
    assert len(data)==sizes[split] and np.array_equal(data[:,0],np.arange(len(data)))
    ix=np.flatnonzero(data[:,3])
    assert len(nodes)==len(ix)
    outcomes=data[:,4:].reshape(len(data),2,len(COLS))
    assert np.array_equal(outcomes[ix,:,:3],np.array([v['labels'] for v in nodes]))
    return nodes,ix,outcomes
@torch.no_grad()
def project(nodes,ctx,static):
    chunks=[]
    for j in range(0,len(nodes),768):
        guard()
        x,_,mask=encode(nodes[j:j+768],ctx,gpu,static)
        assert mask.all()
        # 74 branch4 features plus selected tile public history by relative seat.
        public=x[:,:,68:476].reshape(*x.shape[:2],4,3,34)
        tile=x[:,:,1013:1047]
        card=tile/tile.sum(-1,keepdim=True).clamp_min(1e-9)
        hist=(public*card[:,:,None,None,:]).sum(-1).flatten(2)
        own=(x[:,:,:34]*card).sum(-1,keepdim=True)
        chunks.append(torch.cat((features(x),hist,own),-1))
    out=torch.cat(chunks)
    assert torch.isfinite(out).all() and out.shape[1:]==(2,87)
    return out
class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.body=nn.Sequential(nn.Linear(87,96),nn.SiLU(),nn.Linear(96,48),nn.SiLU())
        self.supply=nn.Linear(48,3)
        self.event=nn.Linear(51,5)
        self.amount=nn.Linear(51,3)
        nn.init.constant_(self.supply.bias,-3.6)
        self.event.bias.data.copy_(torch.tensor([-2.4,-2.5,-1.9,-2.7,-3.]))
    def forward(self,x):
        h=self.body(x)
        f=self.supply(h)
        z=torch.cat([h,torch.sigmoid(f)],-1)
        b=self.event(z)
        conditional=fn.softplus(self.amount(z))
        # Win income, direct principal, ordinary share. Terminal money includes horses only in income/share.
        p=b.sigmoid()
        q=conditional*p[:,:,:3]
        return f,b,conditional,q
def objective(net,x,y):
    f,b,size,q=net(x)
    actual=y[:,:,[0,3,2]]/16
    mask=actual.gt(0)
    # Conditional heads: eventual winner given immediate successful supply; improved route given supply.
    event=fn.binary_cross_entropy_with_logits(b[:,:,:3],mask.float())
    feed=fn.binary_cross_entropy_with_logits(f,y[:,:,14:17])
    cond=fn.binary_cross_entropy_with_logits(b[:,:,3:],y[:,:,[9,17]],reduction='none')
    cond=(cond*y[:,:,8:9]).mean()
    magnitude=fn.smooth_l1_loss(size,actual,reduction='none')
    magnitude=(magnitude*mask).mean()
    err=q-actual
    pair=err.diff(dim=1)
    return event+feed+cond+magnitude+.5*err.square().mean()+pair.square().mean()
def main():
    prepare_gpu()
    E.mkdir()
    guard()
    atomic_json(E/'plan.json',dict(code=digest(Path(__file__)),seeds=seeds,arms=arms,steps=1200,batch=512,lr=.0004,
        gpu=torch.cuda.get_device_name(),isolation='single process 4 GiB allocator, check free 6 GiB every 50 steps',data=digest(L/'passed.json')))
    nodes,ix,y=load_split('train')
    print('train',len(ix),y[ix].sum((0,1)).tolist(),flush=True)
    _,_,ctx=r.inputs(P,gpu)
    labels=torch.tensor(y[ix],dtype=torch.float32,device=gpu)
    results={}
    for arm in arms:
        x=project(nodes,ctx,arm=='prior')
        mu=x.mean((0,1));sd=x.std((0,1)).clamp_min(.001)
        z=((x-mu)/sd).clamp(-5,5)
        for seed in seeds:
            torch.manual_seed(seed)
            rng=torch.Generator(device=gpu).manual_seed(seed)
            net=Head().to(gpu)
            opt=torch.optim.AdamW(net.parameters(),lr=.0004,weight_decay=.02)
            history=[]
            for j in range(1200):
                if j%50==0:guard()
                idx=torch.randint(len(z),(512,),device=gpu,generator=rng)
                loss=objective(net,z[idx],labels[idx])
                opt.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                if j%100==0 or j==1199:history.append(loss.item())
            f=E/f'{arm}-{seed}.pt'
            torch.save(dict(weights=net.cpu().state_dict(),mean=mu.cpu(),sd=sd.cpu(),seed=seed),f)
            results[f.name]=dict(sha=digest(f),history=history)
            print(arm,seed,history[-1],flush=True)
    guard()
    atomic_json(E/'done.json',dict(n=len(ix),models=results,peak=torch.cuda.max_memory_reserved()))
@torch.inference_mode()
def predict(nodes,ctx,arm,swap=False):
    proof=read_json(E/'done.json')
    assert read_json(E/'plan.json')['code']==digest(R/'fit6.py')
    x=project(nodes,ctx,swap or arm=='prior')
    out=[]
    for seed in seeds:
        path=E/f'{arm}-{seed}.pt'
        assert digest(path)==proof['models'][path.name]['sha']
        p=torch.load(path,map_location=gpu,weights_only=True)
        net=Head().to(gpu)
        net.load_state_dict(p['weights'])
        f,b,_,q=net(((x-p['mean'])/p['sd']).clamp(-5,5))
        prob=b.sigmoid()
        feed=f.sigmoid()
        any_feed=feed.sum(-1,keepdim=True).clamp_max(1)
        out.append(torch.cat([16*q,prob[:,:,:3],prob[:,:,3:]*any_feed,feed],-1))
    return torch.stack(out).cpu().numpy().astype(float)
if __name__=='__main__':main()
