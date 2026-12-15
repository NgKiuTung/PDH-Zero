from model18 import *
import audit18
B=D
D=here/'natural18'
audit18.D=D
def check():
    setup8()
    L=read_json(B/'lock.json')
    assert digest(B/'lock.json')==read_json(D/'plan.json')['lock']
    nodes=[n for j in range(128) for n in read_json(D/'test'/str(j)/'nodes.json')['roots']]
    for i,n in enumerate(nodes):
        assert n['id']==i
        n['labels']=[[0]*3]*2
    def t(a):return torch.as_tensor(np.asarray(a),device=device,dtype=torch.float32)
    _,_,ctx=inputs(None,device)
    with torch.no_grad():x=features12(nodes,ctx)
    h=t([n['obs'][:34] for n in nodes])*4
    a=t([n['actions'] for n in nodes]);c=a[:,:,7:41]*4
    copies=(h[:,None]*c).sum(-1);dup=copies>=2
    pub=t([n['obs'][68:476] for n in nodes]).reshape(-1,4,3,34)*4
    disc=(pub[:,:,0].sum(1)[:,None]*c).sum(-1)
    pot=a[:,:,46:54].amax(-1)
    protect=(dup[:,1]<=dup[:,0])&(pot[:,1]>=pot[:,0]-.05)&(a[:,1,66:70]<=a[:,0,66:70]).all(1)
    x=torch.cat([x,torch.stack([copies,dup.float(),disc,(copies+disc>=3).float(),pot],2)],2)
    preds=[]
    for f,sha in sorted(L['weights'].items()):
        assert digest(B/f)==sha
        ck=torch.load(B/f,weights_only=True,map_location=device)
        net=nn.Sequential(nn.Linear(x.size(2),48),nn.SiLU(),nn.Dropout(.25),nn.Linear(48,2)).to(device)
        net.load_state_dict(ck['model']);net.eval()
        with torch.no_grad():preds.append(net(((x-ck['mu'])/ck['sd']).clamp(-4,4)))
    z=torch.stack(preds).mean(0)
    prob=(t(L['prior']).logit()+L['scale']*z[:,:,0]).sigmoid()
    rank=z[:,1,1]-z[:,0,1];lower=prob[:,1]<prob[:,0]
    mask=lower&(rank>0)&protect
    np.savez(D/'decision.npz',**{k:v.cpu().numpy() for k,v in dict(prob=prob,rank=rank,lower=lower,mask=mask,protect=protect,dup=dup).items()})
    atomic_json(D/'lock.json',dict(L,decision=digest(D/'decision.npz')))
    proofs=read_json(D/'complete.json')['shards']
    walls=set();values=[]
    with ProcessPoolExecutor(5,mp_context=multiprocessing.get_context('spawn')) as pool:
        for hashes,ys in pool.map(audit18.inspect18,proofs):
            walls.update(hashes);values.extend(ys)
    y=np.array(values);assert y.shape==(2048,1,2,23)
    np.save(D/'y.npy',y)
    atomic_json(D/'audit.json',dict(sha=digest(D/'y.npy'),replayed=4096,exposures=sorted(walls)))
if __name__=='__main__':check()
