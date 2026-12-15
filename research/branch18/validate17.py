from model17 import *
import csv
def logistic(x):return 1/(1+np.exp(-x.clip(-40,40)))
@torch.inference_mode()
def main():
    setup8()
    lock=read_json(D/'lock.json')
    assert lock['code']==digest(here/'model17.py') and lock['validation']==digest(Path(__file__))
    assert read_json(D/'audit.json')['sha']==digest(D/'y.npy')
    y=np.load(D/'y.npy')
    nodes=[]
    for s in range(24):
        nodes.extend(read_json(D/'test'/str(s)/'nodes.json')['roots'])
    for i,n in enumerate(nodes):
        assert n['id']==i and n['left']==n['back']-n['front']+1
        n['labels']=[[0]*3,[0]*3]
    actions=np.array([n['actions'] for n in nodes])
    loss=actions[:,:,66:70]
    protect=(loss[:,1]<=loss[:,0]+1e-7).all(1)
    strata=np.where((abs(loss[:,1]-loss[:,0])>1e-7).any(1),0,np.where(abs(np.diff(actions[:,:,46:54].max(2),axis=1)[:,0])>=.05,1,2))
    opened=np.array([any(sum(n['obs'][102+j*102:136+j*102])>0 for j in [1,2,3]) for n in nodes])
    _,_,ctx=inputs(None,device)
    x=features12(nodes,ctx)
    d=diff15(y);t=d.mean(1)
    prior=np.array(lock['prior']);center=np.log(prior/(1-prior))
    pred={'zero':np.zeros_like(t),'mean':np.broadcast_to(lock['train_mean'],t.shape)};rates={'constant':np.broadcast_to(prior,t.shape)};dirs={'constant':np.full_like(t,.5)}
    for mode in modes:
        est=[]
        for seed in seeds:
            f=D/f'{mode}{seed}.pt'
            assert digest(f)==lock['weights'][f.name]
            ck=torch.load(f,map_location=device,weights_only=True)
            net=network() if mode=='reg' else Factor(torch.tensor(prior)).to(device)
            net.load_state_dict(ck['state']);net.eval()
            z=((x-ck['mu'])/ck['sd']).clamp(-4,4)
            a=net(z)
            est.append((a[:,1]-a[:,0] if mode=='reg' else torch.stack(a)).cpu().numpy())
        if mode=='reg':pred[mode]=np.mean(est,0);continue
        a,b=np.mean(est,0).astype(float)
        for suffix,(u,v) in [('',(1,1)),('_cal',lock['params'][mode])]:
            k=mode+suffix
            rates[k]=logistic(center+(a-center)*u);dirs[k]=logistic(b*v)
            pred[k]=rates[k]*(2*dirs[k]-1)*lock['magnitude']
    rng=np.random.default_rng(17091)
    idx=rng.integers(384,size=(10000,384))
    def ci(v):return np.quantile(v[idx].mean(1),[.025,.975]).tolist()
    metrics={};policies={};masks={}
    for k,v in pred.items():
        err=(v-t)**2
        metrics[k]=dict(mse=err.mean(0).tolist(),avg=float(err.mean()),vs_zero=ci((err-t*t).mean(1)))
        if k in rates:
            score=v@lock['utility']
            for suffix,m in [('',np.argsort(np.argsort(-score,kind='stable'),kind='stable')<96),('_positive',score>0)]:
                if not suffix and np.unique(score).size<96:continue
                masks[k+suffix]=m
    for k in rates:
        truth=(d!=0)
        q=dirs[k][:,None,:]
        metrics.setdefault(k,{}).update(brier=((rates[k][:,None,:]-truth)**2).mean((0,1)).tolist(),
            conditional=(((q-(d>0))**2*truth).sum((0,1))/truth.sum((0,1)).clip(1)).tolist(),
            correct=(((q>.5)&(d>0))|((q<.5)&(d<0))).sum((0,1)).tolist(),
            ties=((q==.5)&truth).sum((0,1)).tolist())
    delta=y[:,:,1]-y[:,:,0]
    masks['guard']=masks['pc_cal_positive']&protect
    masks['guard_only']=protect
    for k,m in masks.items():
        g=delta*m[:,None,None]
        policies[k]=dict(n=int(m.sum()),delta=g.sum((0,1)).tolist(),lost=int((g[:,:,22]<0).sum()),added=int((g[:,:,22]>0).sum()),
            ci100={j:ci(g[:,:,j].mean(1)*100) for j in [20,3,22,9,6]})
    atomic_json(D/'report.json',dict(columns=COLS+['earned','income_horse','high'],metrics=metrics,policies=policies,events=(d!=0).sum((0,1)).tolist(),promoted=False))
    np.savez_compressed(D/'results.npz',y=y,protect=protect,strata=strata,opened=opened,**pred,**{k+'_mask':v for k,v in masks.items()})
    with (D/'events.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['root','world','positive','score','principal0','principal1','earned0','earned1','feed0','feed1','fed_winner0','fed_winner1','net0','net1'])
        for i,j in zip(*np.where((d!=0).any(2))):
            w.writerow([i,j,int(masks['pc_cal_positive'][i]),pred['pc_cal'][i]@lock['utility'],*y[i,j].T[[3,20,8,9,6]].flatten()])
    print(metrics['pc_cal'],flush=True)
if __name__=='__main__':main()