from model14 import *
import csv
@torch.inference_mode()
def main():
    setup8()
    lock=read_json(D/'lock.json')
    assert lock['code']==digest(here/'model14.py') and lock['validation']==digest(Path(__file__))
    nodes,y=data('test')
    _,_,ctx=inputs(None,device)
    x=features12(nodes,ctx)
    d=y[:,:,1]-y[:,:,0]
    scores={};pred={};masks={};results={};values={}
    for mode in ['random','stratified','wide','deep']:
        est=[]
        for seed in seeds:
            f=D/f'{mode}{seed}.pt'
            assert digest(f)==lock['weights'][f.name]['sha']
            ck=torch.load(f,map_location=device,weights_only=True)
            net=network().eval();net.load_state_dict(ck['state'])
            z=((x-ck['mu'])/ck['sd']).clamp(-4,4)
            a=net(z);est.append((a[:,1]-a[:,0]).cpu().numpy())
        p=np.mean(est,0);pred[mode]=p
        scores[mode]=p@lock['utility']
        masks[mode]=np.argsort(np.argsort(-scores[mode],kind='stable'),kind='stable')<128
        masks[mode+'_positive']=scores[mode]>0
    rng=np.random.default_rng(14073)
    draws=rng.integers(512,size=(10000,512))
    def ci(v):
        return {COLS12[j]:np.quantile(v[:,j][draws].mean(1)*100,[.025,.975]).tolist() for j in [20,3,1,7,22,8,9,6]}
    COLS12=COLS+['earned','income_horse','high']
    for k,m in masks.items():
        v=y[:,0:4,0].copy();v[m]=y[m,:,1];values[k]=v
        delta=v-y[:,:,0]
        results[k]=dict(roots=int(m.sum()),delta=delta.sum((0,1)).tolist(),lost=int((delta[:,:,22]<0).sum()),added=int((delta[:,:,22]>0).sum()),ci100=ci(delta.mean(1)))
    diff=values['stratified']-values['random']
    comparisons={}
    for first,second in [('stratified','random'),('wide','deep'),('stratified','wide')]:
        for suffix in ['', '_positive']:
            v=values[first+suffix]-values[second+suffix]
            comparisons[first+'-'+second+suffix]=dict(delta=v.sum((0,1)).tolist(),ci=ci(v.mean(1)))
    metrics={}
    for j in [20,3,22,7,8,9]:
        v=d[:,:,j]
        metrics[COLS12[j]]=dict(changed=int((v!=0).any(1).sum()),opposite=int(((v.min(1)<0)&(v.max(1)>0)).sum()),single_nonzero=int((v[:,0]!=0).sum()))
    truth=d[:,:,[20,3,22,7,8,9]].mean(1)/[12,8,1,1,1,1]
    report=dict(comparisons=comparisons,columns=COLS12,baseline=y[:,:,0].sum((0,1)).tolist(),results=results,contrast=diff.sum((0,1)).tolist(),
        ci100=ci(diff.mean(1)),overlap=int((masks['random']&masks['stratified']).sum()),variation=metrics,
        mse={k:((v-truth)**2).mean(0).tolist() for k,v in {**pred,'zero':np.zeros_like(truth)}.items()},promoted=False)
    atomic_json(D/'report.json',report)
    np.savez_compressed(D/'paired.npz',y=y,**masks,**{k+'_pred':v for k,v in pred.items()})
    with (D/'worlds.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['id','world','random','stratified','random_score','stratified_score',*COLS12])
        for i,n in enumerate(nodes):
            for j in range(4):w.writerow([n['id'],j,int(masks['random'][i]),int(masks['stratified'][i]),scores['random'][i],scores['stratified'][i],*d[i,j]])
    print(report['contrast'],report['ci100'])
if __name__=='__main__':main()
