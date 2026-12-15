from model15 import *
from redata15 import data
R15=here/"confirm15"
import csv
def logistic(x):return 1/(1+np.exp(-x.clip(-40,40)))
@torch.inference_mode()
def main():
    setup8()
    lock=read_json(D/'lock.json')
    assert lock['code']==digest(here/'model15.py') and lock['validation']==digest(here/'validate15.py')
    nodes,y=data('test')
    _,_,ctx=inputs(None,device)
    x=features12(nodes,ctx)
    d=diff15(y);t=d.mean(1)
    prior=np.array(lock['prior']);center=np.log(prior/(1-prior))
    pred={'zero':np.zeros_like(t)};rates={'constant':np.broadcast_to(prior,t.shape)};dirs={'constant':np.full_like(t,.5)}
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
    rng=np.random.default_rng(15091)
    idx=rng.integers(512,size=(10000,512))
    def ci(v):return np.quantile(v[idx].mean(1),[.025,.975]).tolist()
    metrics={};policies={};masks={}
    for k,v in pred.items():
        err=(v-t)**2
        metrics[k]=dict(mse=err.mean(0).tolist(),avg=float(err.mean()),vs_zero=ci((err-t*t).mean(1)))
        if k in rates:
            score=v@lock['utility']
            for suffix,m in [('',np.argsort(np.argsort(-score,kind='stable'),kind='stable')<128),('_positive',score>0)]:
                if not suffix and np.unique(score).size<128:continue
                masks[k+suffix]=m
    for k in rates:
        truth=(d!=0)
        q=dirs[k][:,None,:]
        metrics.setdefault(k,{}).update(brier=((rates[k][:,None,:]-truth)**2).mean((0,1)).tolist(),
            conditional=(((q-(d>0))**2*truth).sum((0,1))/truth.sum((0,1)).clip(1)).tolist(),
            correct=(((q>.5)&(d>0))|((q<.5)&(d<0))).sum((0,1)).tolist(),
            ties=((q==.5)&truth).sum((0,1)).tolist())
    delta=y[:,:,1]-y[:,:,0]
    for k,m in masks.items():
        g=delta*m[:,None,None]
        policies[k]=dict(n=int(m.sum()),delta=g.sum((0,1)).tolist(),lost=int((g[:,:,22]<0).sum()),added=int((g[:,:,22]>0).sum()),
            ci100={j:ci(g[:,:,j].mean(1)*100) for j in [20,3,22,9,6]})
    atomic_json(R15/'report.json',dict(columns=COLS+['earned','income_horse','high'],metrics=metrics,policies=policies,events=(d!=0).sum((0,1)).tolist(),promoted=False))
    np.savez_compressed(R15/'results.npz',y=y,**pred,**{k+'_mask':v for k,v in masks.items()})
    with (R15/'events.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['root','world','positive','score','principal0','principal1','earned0','earned1','feed0','feed1','fed_winner0','fed_winner1','net0','net1'])
        for i,j in zip(*np.where((d!=0).any(2))):
            w.writerow([i,j,int(masks['pc_cal_positive'][i]),pred['pc_cal'][i]@lock['utility'],*y[i,j].T[[3,20,8,9,6]].flatten()])
    print(metrics['pc_cal'],flush=True)
if __name__=='__main__':main()
