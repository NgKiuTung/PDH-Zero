from select10 import *
import data10
D11=here/'branch11'
seeds11=[11003,11027,11047,11057,11059]
def calibrate11(o,t):
    # Conditional direction given an outcome-changing discard, symmetric intercept zero.
    a=np.ones(8)
    d=o[:,1]-o[:,0]
    for j in range(25):
        p=sigmoid(a*d)
        a=np.clip(a-(((p-(t==2))*d*(t>0)).sum(0)+3*a)/((p*(1-p)*d*d*(t>0)).sum(0)+3),0,2)
    return a
def apply11(o,a):
    d=o[...,1,:]-o[...,0,:]
    mass=1-1/(1+np.exp(o.clip(-30,30)).sum(-2))
    p=sigmoid(d*a)
    return np.stack([mass*(1-p),mass*p],-2)
def fit():
    setup8()
    D11.mkdir()
    _,_,ctx=inputs(None,device)
    xs=[];ys=[];splits={};folds=[]
    rng=np.random.default_rng(11071)
    for split in ['train','fresh','old9','old10']:
        nodes,ix,y=({'old9':data9,'old10':data10}[split].dataset('validation') if split.startswith('old') else load8(split))
        xs.append(project10(nodes,ctx));ys.append(labels(y[ix]))
        folds.extend((rng.permutation(len(y))%5)[ix])
        splits[split]=[len(y),len(ix)]
        print(split,splits[split],flush=True)
        del nodes
    x=torch.cat(xs);t=torch.tensor(np.concatenate(ys),device=device)
    fold=torch.tensor(folds,device=device)
    oof=torch.empty(len(t),2,8,device=device)
    proof={}
    for i,seed in enumerate(seeds11):
        torch.manual_seed(seed)
        ids=torch.where(fold!=i)[0]
        mu=x[ids].mean((0,1));sd=x[ids].std((0,1)).clamp_min(.001)
        z=((x-mu)/sd).clamp(-5,5)
        freq=(t[ids]>0).float().mean(0)/2
        net=Duel().to(device)
        net.net[-1].bias.data.copy_(torch.log(freq.clamp_min(.0001)/(1-2*freq)))
        opt=torch.optim.AdamW(net.parameters(),lr=.00045,weight_decay=.06)
        trace=[]
        for j in range(750):
            if j%50==0:guard()
            k=ids[torch.randint(len(ids),(768,),device=device)]
            s=net(z[k]);truth=t[k]
            diff=s[:,2]-s[:,1]
            cond=fn.binary_cross_entropy_with_logits(diff,(truth==2).float(),reduction='none')
            loss=fn.cross_entropy(s,truth)+.18*(cond*(truth>0)).sum()/(truth>0).sum().clamp_min(1)
            opt.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
            if j%100==0 or j==749:trace.append(loss.item())
        with torch.no_grad():oof[fold==i]=net.eval()(z[fold==i])[:,1:]
        f=D11/f'{seed}.pt'
        torch.save(dict(state=net.cpu().state_dict(),mu=mu.cpu(),sd=sd.cpu()),f)
        proof[f.name]=dict(sha=digest(f),trace=trace)
        print(seed,trace[-1],flush=True)
    o=oof.cpu().numpy().astype(float);target=t.cpu().numpy()
    assert np.isfinite(o).all()
    a=calibrate11(o,target)
    np.savez_compressed(D11/'oof.npz',fold=fold.cpu().numpy(),target=target,logits=o)
    atomic_json(D11/'trained.json',dict(code=digest(Path(__file__)),splits=splits,weights=proof,prior=((target>0).mean(0)/2).tolist(),temperature_inverse=a.tolist(),gpu=torch.cuda.get_device_name()))
@torch.inference_mode()
def predict11(nodes,ctx):
    info=read_json(D11/'trained.json')
    assert info['code']==digest(here/'model11.py')
    x=project10(nodes,ctx)
    out=[]
    for seed in seeds11:
        f=D11/f'{seed}.pt'
        assert digest(f)==info['weights'][f.name]['sha']
        ck=torch.load(f,weights_only=True,map_location=device)
        net=Duel().to(device).eval();net.load_state_dict(ck['state'])
        z=((x-ck['mu'])/ck['sd']).clamp(-5,5)
        out.append(net(z)[:,1:].cpu().numpy())
    return apply11(np.stack(out).astype(float),np.array(info['temperature_inverse']))
if __name__=='__main__':fit()
