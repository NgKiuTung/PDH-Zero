from model16 import *
import more16
from validate16 import logistic
import json
@torch.inference_mode()
def main():
    setup8()
    nodes,y=more16.data('test')
    old=read_json(D/'test/nodes.json')['roots']
    keys=set()
    for root,n in zip(old,nodes,strict=True):
        assert all(root[k]==n[k] for k in root if k!='keys')
        keys.update(root['keys']+n['keys'])
    assert len(keys)==6144
    z=np.load(D/'results.npz')
    lock=read_json(D/'lock.json')
    _,_,ctx=inputs(None,device)
    x=features12(nodes,ctx);pred=[]
    prior=np.array(lock['prior']);center=np.log(prior/(1-prior))
    for seed in seeds:
        f=D/f'pc{seed}.pt'
        assert digest(f)==lock['weights'][f.name]
        ck=torch.load(f,map_location=device,weights_only=True)
        net=Factor(torch.tensor(prior)).to(device)
        net.load_state_dict(ck['state']);net.eval()
        pred.append(torch.stack(net(((x-ck['mu'])/ck['sd']).clamp(-4,4))).cpu().numpy())
    a,b=np.mean(pred,0).astype(float);u,v=lock['params']['pc']
    p=logistic(center+(a-center)*u)*(2*logistic(b*v)-1)*lock['magnitude']
    assert np.allclose(p,z['pc_cal'],atol=1e-7)
    p=z['pc_cal']
    np.save(D/'extra.npy',y)
    full=np.concatenate([z['y'],y],axis=1)
    delta=full[:,:,1]-full[:,:,0]
    util=diff15(full)@lock['utility']
    rng=np.random.default_rng(16107)
    idx=rng.integers(256,size=(10000,256))
    def ci(x):return np.quantile(x[idx].mean(1),[.025,.975]).tolist()
    summary={}
    for name,Y in [('third',y),('full',full)]:
        t=diff15(Y).mean(1)
        err=((p-t)**2-t**2).mean(1)
        info=dict(zero=float((t*t).mean()),mse=float(((p-t)**2).mean()),ci=ci(err))
        for k in ['pc_cal','pc_cal_positive']:
            m=z[k+'_mask'];g=Y[m,:,1]-Y[m,:,0]
            info[k]=dict(delta=g.sum((0,1)).tolist(),lost=int((g[:,:,22]<0).sum()),added=int((g[:,:,22]>0).sum()),
                saved=int((-g[:,:,3]).clip(0).sum()),added_principal=int(g[:,:,3].clip(0).sum()),common=int(Y[m,:,:,3].min(2).sum()),
                created=int((g[:,:,8]>0).sum()),prevented=int((g[:,:,8]<0).sum()))
        summary[name]=info
    for k,x in [('utility',util),('high',delta[:,:,22]),('principal',-delta[:,:,3]),('feed',-delta[:,:,8]),('earned',delta[:,:,20]),('winner',-delta[:,:,9])]:
        first=x[:,:8].sum(1);last=x[:,16:].sum(1)
        m=first>0
        g=delta[m,16:]
        mean=x.mean(1);noise=x.var(1,ddof=1)
        power=mean**2-noise/24
        summary[k]=dict(agree=int((first*last>0).sum()),reverse=int((first*last<0).sum()),n=int(m.sum()),delta=g.sum((0,1)).tolist(),
            power=float(power.mean()),ci=ci(power),between=float(mean.var(ddof=1)-noise.mean()/24))
    # Null reference: randomize the order of actions independently per world, holding event magnitudes fixed.
    for name,x in [('first16',delta[:,:16,8]),('all24',delta[:,:,8])]:
        counts=(x!=0).sum(1)
        observed=(x.sum(1)**2).sum()
        sims=((2*rng.binomial(counts,.5,size=(20000,256))-counts)**2).sum(1)
        summary[name]=dict(obs=int(observed),expected=int(counts.sum()),lower=float((1+(sims<=observed).sum())/20001))
    atomic_json(D/'replication.json',summary)
    print(summary['full'])
if __name__=='__main__':main()
