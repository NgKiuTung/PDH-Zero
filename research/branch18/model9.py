from select8 import *
D9=here/'branch9'
seeds9=[9103,9109,9127]
def targets(t):
    inc=t[:,:,20]
    pr=t[:,:,3]
    flags=np.stack([inc>0,inc>=12,inc>=16,pr>0,t[:,:,9]>0,t[:,:,8]>0],-1)
    return np.concatenate([flags[:,:,:3]&~flags[:,::-1,:3],(pr>pr[:,::-1])[:,:,None],flags[:,:,4:],flags[:,:,:4]],-1).astype('float32')
class Change(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.Sequential(nn.Linear(87,128),nn.SiLU(),nn.Linear(128,64),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(192,96),nn.SiLU(),nn.Dropout(.15),nn.Linear(96,10))
    def forward(self,x):
        a=self.enc(x);b=a.flip(1)
        return self.head(torch.cat([a,b,a-b],-1))
def fit():
    setup8()
    D9.mkdir()
    nodes,ix,y=load8('train')
    _,_,ctx=inputs(None,device)
    raw=old.project(nodes,ctx,False).detach()
    mu=raw.mean((0,1));sd=raw.std((0,1)).clamp_min(.001)
    z=((raw-mu)/sd).clamp(-5,5)
    t=torch.tensor(targets(y[ix]),device=device)
    # Symmetric parent weights retain both orders. Calibrate each head on natural frequencies.
    weights=1+5*t[:,:,1].amax(1)+2*t[:,:,3].amax(1)+2*t[:,:,4].amax(1)
    proof={}
    for mode in ('rare','uniform'):
        for seed in seeds9:
            torch.manual_seed(seed)
            gen=torch.Generator(device=device).manual_seed(seed)
            net=Change().to(device)
            w=weights if mode=='rare' else torch.ones_like(weights)
            freq=(w[:,None,None]*t).sum((0,1))/(2*w.sum())
            net.head[-1].bias.data.copy_(freq.logit())
            opt=torch.optim.AdamW(net.parameters(),lr=.00045,weight_decay=.04)
            trace=[]
            batches=torch.multinomial(w,512*650,replacement=True,generator=gen).reshape(650,512)
            for j,k in enumerate(batches):
                if j%50==0:guard()
                loss=fn.binary_cross_entropy_with_logits(net(z[k]),t[k])
                opt.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
                if j%100==0 or j==649:trace.append(loss.item())
            f=D9/f'{mode}{seed}.pt'
            torch.save(dict(state=net.cpu().state_dict(),mu=mu.cpu(),sd=sd.cpu()),f)
            proof[f.name]=dict(sha=digest(f),trace=trace)
            print(f.name,trace[-1],flush=True)
    atomic_json(D9/'trained.json',dict(code=digest(Path(__file__)),parents=len(y),nodes=len(ix),weights=proof,prior=t.mean((0,1)).tolist(),device=torch.cuda.get_device_name(),reserved=torch.cuda.max_memory_reserved()))
@torch.inference_mode()
def logits(raw,mode):
    out=[]
    info=read_json(D9/'trained.json')
    assert digest(here/'model9.py')==info['code']
    for seed in seeds9:
        f=D9/f'{mode}{seed}.pt'
        assert digest(f)==info['weights'][f.name]['sha']
        ck=torch.load(f,map_location=device,weights_only=True)
        net=Change().to(device).eval()
        net.load_state_dict(ck['state'])
        out.append(net(((raw-ck['mu'])/ck['sd']).clamp(-5,5)).cpu().numpy())
    return np.mean(out,0,dtype=float)
if __name__=='__main__':fit()
