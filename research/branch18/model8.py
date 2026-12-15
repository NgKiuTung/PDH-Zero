from local import *
from torch.nn import functional as fn
D8=here/'branch8'
V=here/'fresh'
seeds8=[8101,8107,8111]
def setup8():
    configure()
    train7.T=local/'trained';train7.H=local
    assert read_json(local/'retrained.json')['differing_masks']==dict.fromkeys(['bo','random','unprotected','swap','previous','veto'],0)
def load8(split):
    if split=='fresh':
        assert (D8/'lock.json').exists()
        import fresh_data
        return fresh_data.dataset('validation')
    return train7.dataset(split)
class Paired(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.Sequential(nn.Linear(87,96),nn.SiLU(),nn.Linear(96,48),nn.SiLU())
        self.head=nn.Linear(48,10)
        self.cross=nn.Sequential(nn.Linear(144,64),nn.SiLU(),nn.Linear(64,8))
        self.head.bias.data[:8]=torch.tensor([-2.4,-3.,-3.6,-4.6,-3.,-3.,-3.,-3.])
        self.cross[-1].bias.data[:6]=torch.tensor([-4.,-4.,-4.5,-5.,-4.,-4.])
    def forward(self,x):
        a=self.enc(x);b=a.flip(1)
        return self.head(a),self.cross(torch.cat([a,b,a-b],-1))
def loss8(model,x,y):
    a,c=model(x)
    inc=y[:,:,20];pr=y[:,:,3]
    flags=torch.stack([inc>0,inc>=8,inc>=12,inc>=16,pr>0,*y[:,:,14:17].unbind(-1)],-1).float()
    losses=flags[:,:,:5]*(1-flags.flip(1)[:,:,:5])
    opp=torch.cat([losses,y[:,:,9:10]],-1)
    # Forecast the positive part of lost money in both directions; no horse uplift.
    amt=torch.stack([inc,pr],-1)/12
    gap=(amt-amt.flip(1)).relu()
    m=fn.softplus(a[:,:,8:]);g=fn.softplus(c[:,:,6:])
    err=m*a[:,:,[0,4]].sigmoid()-amt
    return (fn.binary_cross_entropy_with_logits(a[:,:,:8],flags)
      +fn.binary_cross_entropy_with_logits(c[:,:,:6],opp)
      +((m-amt).square()*amt.gt(0)).mean()
      +((g-gap).square()*gap.gt(0)).mean()
      +err.diff(dim=1).square().mean()+.2*(a[:,:,1:4].sigmoid()-a[:,:,:3].sigmoid()).relu().mean())
def train():
    setup8()
    D8.mkdir()
    atomic_json(D8/'design.json',dict(code=digest(Path(__file__)),primary='branch8 overlay on reconstructed Branch7 BO; signed opportunity cost for 8/12/16, earned and principal; frozen validation',
        goals='preserve high-value wins, income principal, direct loss, net and tail; no automatic promotion',seeds=seeds8,steps=900))
    nodes,ix,y=load8('train')
    _,_,ctx=inputs(None,device)
    raw=old.project(nodes,ctx,False)
    mu=raw.mean((0,1));sd=raw.std((0,1)).clamp_min(.001)
    z=((raw-mu)/sd).clamp(-5,5)
    labels=torch.tensor(y[ix],device=device,dtype=torch.float32)
    proof={}
    for seed in seeds8:
        torch.manual_seed(seed)
        gen=torch.Generator(device=device).manual_seed(seed)
        net=Paired().to(device)
        opt=torch.optim.AdamW(net.parameters(),lr=.00035,weight_decay=.03)
        trace=[]
        for j in range(900):
            if j%50==0:guard()
            k=torch.randint(len(ix),(512,),device=device,generator=gen)
            loss=loss8(net,z[k],labels[k])
            opt.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
            if j%100==0 or j==899:trace.append(loss.item())
        f=D8/f'{seed}.pt'
        torch.save(dict(state=net.cpu().state_dict(),mu=mu.cpu(),sd=sd.cpu()),f)
        proof[f.name]=dict(sha=digest(f),loss=trace)
        print(seed,trace[-1],flush=True)
    atomic_json(D8/'trained.json',dict(weights=proof,device=torch.cuda.get_device_name(),max_reserved=torch.cuda.max_memory_reserved()))
@torch.inference_mode()
def signals(nodes,ctx,swap=False):
    x7,_,p7=bo7.info(nodes,ctx,swap)
    w7=read_json(local/'lock.json')['arms']['bo']['w']
    ref=bo7.policy(x7,w7)
    raw=old.project(nodes,ctx,swap)
    predictions=[]
    for seed in seeds8:
        path=D8/f'{seed}.pt'
        assert digest(path)==read_json(D8/'trained.json')['weights'][path.name]['sha']
        ck=torch.load(path,map_location=device,weights_only=True)
        net=Paired().to(device)
        net.load_state_dict(ck['state'])
        a,c=net(((raw-ck['mu'])/ck['sd']).clamp(-5,5))
        p=a[:,:,:8].sigmoid();q=c[:,:,:6].sigmoid()
        pred=torch.cat([p,q,12*fn.softplus(a[:,:,8:])*p[:,:,[0,4]],12*fn.softplus(c[:,:,6:])*q[:,:,[0,4]]],-1)
        predictions.append(pred.cpu().numpy())
    preds=np.stack(predictions).astype(float)
    p=preds.mean(0)
    diff=p[:,1]-p[:,0]
    adv=diff[:,14]+.5*diff[:,16]
    principal=diff[:,15]+.5*diff[:,17]
    high=(diff[:,1:4]+diff[:,9:12]).mean(1)
    risk=preds[:,:,0,10].std(0)
    features=np.column_stack([adv,-principal,12*high,-8*diff[:,4],-12*diff[:,13],-12*risk,-12*p[:,0,10]])
    return ref,features,p,x7
if __name__=='__main__':train()
