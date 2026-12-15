from fresh7 import *
import fit6 as old
from audit6 import measure,ledger,SimpleNamespace,payment_attribution,COLS
from torch import nn
from torch.nn import functional as fn
import fit6
T=H/'trained'
device=torch.device('cuda')
seeds7=(7351,7357,7369)
def guard7():
    free,total=torch.cuda.mem_get_info()
    assert free>6*2**30 and not (H/'STOP').exists()
    with (H/'memory.log').open('a') as f:print(time.time(),free,torch.cuda.max_memory_reserved(),file=f)
def initgpu():
    old.prepare_gpu()
    old.guard=guard7
    guard7()
def income(h,seat):
    paid=payment_attribution(SimpleNamespace(**h),seat)['payments']
    inc=[x for x in paid if x['winner']==seat]
    earned=sum(x['before_horses'] for x in inc)
    horse=sum(x['horse_uplift'] for x in inc)
    assert earned+horse==max(0,h['receipt'][seat])
    return [earned,horse,int(earned>=12)]
def dataset(split):
    fresh=split=='validation'
    root=H if fresh else B
    if fresh:assert (H/'lock.json').exists()
    info=read_json(root/'complete.json')
    if not fresh:nodes0,ix0,y0=old.load_split(split)
    nodes=[];ix=[];values=[];walls=set()
    for proof in sorted((p for p in info['shards'] if p['split']==split),key=lambda p:p['shard']):
        folder=root/split/('shard-%03d'%proof['shard'])
        path=folder/'parents.jsonl';replay=folder/'hands.jsonl.gz'
        assert digest(path)==proof['sha'] and digest(replay)==proof['replays']
        with gzip.open(replay) as g,path.open() as f:
            for l in f:
                row=json.loads(l);i=len(values);seat=row['seat'];node=row['node']
                assert row['id']==i
                if fresh:assert row['seed']==derived_seed(i,'branch7-high-win')
                if node:nodes.append(node);ix.append(i)
                outcomes=[]
                for j,key in enumerate(row['digests']):
                    h=json.loads(next(g));tr=h['transcript']
                    assert tr['state_sha256']==key and h['audit']['session_seed']==row['seed']
                    if not j:
                        wall=tr['wall']
                        fp=wall_fingerprint(wall)
                        assert fp not in walls
                        walls.add(fp)
                        if fresh:
                            ordered=list(range(136));random.Random(row['seed']).shuffle(ordered)
                            assert ordered==wall
                    else:assert tr['wall']==wall
                    base=measure(h,seat,node) if fresh else y0[i,j].tolist()
                    add=income(h,seat) if base[7] else [0]*3
                    assert sum(add[:2])==base[0]
                    outcomes.append(base+add)
                values.append([outcomes[0],outcomes[-1]])
            assert not g.read()
    assert len(values)==sizes[split]
    return nodes,np.array(ix),np.array(values)
class Opportunity(nn.Module):
    def __init__(self):
        super().__init__()
        self.core=nn.Sequential(nn.Linear(87,96),nn.SiLU(),nn.Linear(96,48),nn.SiLU())
        self.classify=nn.Linear(48,5)
        self.amount=nn.Linear(48,2)
        self.lost=nn.Sequential(nn.Linear(144,32),nn.SiLU(),nn.Linear(32,2))
        self.classify.bias.data.copy_(torch.tensor([-2.5,-3.5,-4.,-5.,-6.]))
        nn.init.constant_(self.lost[-1].bias,-4.)
    def forward(self,x):
        h=self.core(x)
        c=self.classify(h)
        amt=fn.softplus(self.amount(h))
        rev=h.flip(1)
        lost=self.lost(torch.cat([h,rev,h-rev],-1))
        return c,amt,lost
def train():
    initgpu()
    T.mkdir()
    atomic_json(T/'plan.json',dict(code=digest(Path(__file__)),seeds=seeds7,steps=900,batch=512,lr=.00035,
        purpose='paired win opportunity, base income, direct principal, horse-free high-win loss, conditional severity'))
    nodes,ix,y=dataset('train')
    print('train',len(ix),y[ix].sum((0,1)).tolist(),flush=True)
    _,_,ctx=r.inputs(P,device)
    raw=old.project(nodes,ctx,False)
    mu=raw.mean((0,1));sd=raw.std((0,1)).clamp_min(.001)
    x=((raw-mu)/sd).clamp(-5,5)
    labels=torch.tensor(y[ix],device=device,dtype=torch.float32)
    money=labels[:,:,[20,3]]/12
    flags=labels[:,:,[7,5,8,9,22]]
    lost=flags[:,:,[0,4]]*(1-flags.flip(1)[:,:,[0,4]])
    print('loss events',lost.sum((0,1)).tolist(),flush=True)
    proof={}
    for seed in seeds7:
        torch.manual_seed(seed)
        gen=torch.Generator(device=device).manual_seed(seed)
        net=Opportunity().to(device)
        opt=torch.optim.AdamW(net.parameters(),lr=.00035,weight_decay=.03)
        trace=[]
        for j in range(900):
            if j%50==0:guard7()
            k=torch.randint(len(ix),(512,),device=device,generator=gen)
            c,a,b=net(x[k])
            err=a*c[:,:,:2].sigmoid()-money[k]
            loss=fn.binary_cross_entropy_with_logits(c,flags[k])+fn.binary_cross_entropy_with_logits(b,lost[k])
            loss+=((a-money[k]).square()*flags[k,:,:2]).mean()+err.diff(dim=1).square().mean()
            opt.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
            if j%100==0 or j==899:trace.append(loss.item())
        f=T/f'{seed}.pt'
        torch.save(dict(state=net.cpu().state_dict(),mu=mu.cpu(),sd=sd.cpu()),f)
        proof[f.name]=dict(sha=digest(f),loss=trace)
        print(seed,trace[-1],flush=True)
    atomic_json(T/'done.json',proof)
@torch.inference_mode()
def predict7(nodes,ctx,swap=False):
    assert digest(R/'train7.py')==read_json(T/'plan.json')['code']
    raw=old.project(nodes,ctx,swap)
    outputs=[]
    for s in seeds7:
        f=T/f'{s}.pt'
        assert digest(f)==read_json(T/'done.json')[f.name]['sha']
        saved=torch.load(f,map_location=device,weights_only=True)
        net=Opportunity().to(device)
        net.load_state_dict(saved['state'])
        c,a,b=net(((raw-saved['mu'])/saved['sd']).clamp(-5,5))
        outputs.append(torch.cat([a*c[:,:,:2].sigmoid()*12,c.sigmoid(),b.sigmoid()],-1))
    return torch.stack(outputs).cpu().numpy().astype(float)
if __name__=='__main__':train()
