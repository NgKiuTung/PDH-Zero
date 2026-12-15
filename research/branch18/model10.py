from select9 import *
import data9
D10=here/'branch10'
seeds10=[10007,10009,10037]
def labels(y):
    inc=y[:,:,20];pr=y[:,:,3]
    event=np.stack([inc>0,inc>=12,inc>=16,pr>0,y[:,:,9]>0,y[:,:,8]>0,y[:,:,17]>0,y[:,:,19]>0],-1)
    changed=event&~event[:,::-1]
    changed[:,:,3]=pr>pr[:,::-1]
    return (changed[:,0]+2*changed[:,1]).astype('int64')
def project10(nodes,ctx):
    x=old.project(nodes,ctx,False)
    # Include own pairs, unseen count proxies and distance to end; no transcript fields.
    hand=torch.tensor([n['obs'][:34] for n in nodes],device=device,dtype=x.dtype)
    card=torch.tensor([[a[7:41] for a in n['actions']] for n in nodes],device=device,dtype=x.dtype)
    left=torch.tensor([n['left'] for n in nodes],device=device,dtype=x.dtype)
    after=hand[:,None]-card
    extra=torch.stack([left[:,None].expand(-1,2),after.square().sum(2),after[:,:,:27].reshape(len(nodes),2,3,9).sum(-1).amax(-1),after[:,:,27:].sum(2)],-1)
    return torch.cat([x,extra],2)
class Duel(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.Sequential(nn.Linear(91,128),nn.SiLU(),nn.Linear(128,64),nn.SiLU())
        self.net=nn.Sequential(nn.Linear(192,96),nn.SiLU(),nn.Dropout(.2),nn.Linear(96,8))
    def forward(self,x):
        a=self.enc(x);b=a.flip(1)
        s=self.net(torch.cat([a,b,a-b],2))
        return torch.cat([torch.zeros_like(s[:,:1]),s],1)
def fit():
    setup8()
    D10.mkdir()
    _,_,ctx=inputs(None,device)
    xs=[];ys=[];splits={}
    for split in ['train','fresh','old9']:
        nodes,ix,y=data9.dataset('validation') if split=='old9' else load8(split)
        xs.append(project10(nodes,ctx));ys.append(labels(y[ix]))
        splits[split]=[len(y),len(ix)]
        print(split,splits[split],flush=True)
        del nodes
    x=torch.cat(xs);t=torch.tensor(np.concatenate(ys),device=device)
    mu=x.mean((0,1));sd=x.std((0,1)).clamp_min(.001)
    z=((x-mu)/sd).clamp(-5,5)
    freq=(t>0).float().mean(0)/2
    proof={}
    for seed in seeds10:
        torch.manual_seed(seed)
        net=Duel().to(device)
        net.net[-1].bias.data.copy_(torch.log(freq.clamp_min(.0001)/(1-2*freq)))
        opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.05)
        trace=[]
        for j in range(850):
            if j%50==0:guard()
            k=torch.randint(len(t),(768,),device=device)
            loss=fn.cross_entropy(net(z[k]),t[k])
            opt.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
            if j%100==0 or j==849:trace.append(loss.item())
        f=D10/f'{seed}.pt'
        torch.save(dict(state=net.cpu().state_dict(),mu=mu.cpu(),sd=sd.cpu()),f)
        proof[f.name]=dict(sha=digest(f),trace=trace)
        print(seed,trace[-1],flush=True)
    atomic_json(D10/'trained.json',dict(code=digest(Path(__file__)),splits=splits,weights=proof,prior=freq.tolist(),gpu=torch.cuda.get_device_name()))
@torch.inference_mode()
def predict10(nodes,ctx):
    info=read_json(D10/'trained.json')
    assert info['code']==digest(here/'model10.py')
    x=project10(nodes,ctx)
    out=[]
    for seed in seeds10:
        f=D10/f'{seed}.pt'
        assert digest(f)==info['weights'][f.name]['sha']
        ck=torch.load(f,weights_only=True,map_location=device)
        net=Duel().to(device).eval();net.load_state_dict(ck['state'])
        z=((x-ck['mu'])/ck['sd']).clamp(-5,5)
        out.append(net(z).softmax(1)[:,1:].cpu().numpy())
        assert torch.allclose(net(z[:32]),net(z[:32].flip(1))[:,[0,2,1]],atol=1e-5)
    return np.mean(out,0,dtype=float)
if __name__=='__main__':fit()
