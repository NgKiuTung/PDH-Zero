from optimize6 import *
from collections import Counter
V=B/'validation-results'
def paired(v,a,draws):
    d=v-a
    ci={}
    for key in ['principal','direct','share','income','score','win','direct_hand','feed','feed_winner','linked_share']:
        idx=COLS.index(key)
        est=np.concatenate([d[:,idx][b].mean(1) for b in np.array_split(draws,50)])
        ci[key]=(100*np.quantile(est,[.025,.975])).tolist()
    return dict(delta=d.sum(0).tolist(),ci100=ci,tail_delta=totals(v)['tail']-totals(a)['tail'],
        raised_principal=int((d[:,3]>0).sum()),lowered_principal=int((d[:,3]<0).sum()),
        changed_scores=int((d[:,6]!=0).sum()),more_wins=int((d[:,7]>0).sum()),lost_wins=int((d[:,7]<0).sum()),
        phase=[d[np.arange(len(v))%3==i].sum(0).tolist() for i in range(3)],
        seat=[d[np.arange(len(v))%4==i].sum(0).tolist() for i in range(4)])
def main():
    prepare_gpu()
    lock=read_json(Q/'locked.json')
    assert lock['plan']==digest(Q/'plan.json') and read_json(Q/'plan.json')['train']==digest(E/'done.json')
    V.mkdir()
    atomic_json(V/'plan.json',dict(code=digest(Path(__file__)),lock=digest(Q/'locked.json'),n=8192,bootstrap=10000,
        analysis='prelocked diagnostic arms, fixed training seeds. Independent wall bootstrap. Never use evaluation to retune.'))
    nodes,ix,y=load_split('validation')
    _,_,ctx=r.inputs(P,gpu)
    pred=predict(nodes,ctx,'dynamic')
    x=attributes(pred,nodes)
    prev=predict(nodes,ctx,'prior')
    swap=predict(nodes,ctx,'dynamic',True)
    w=np.array(lock['models']['dynamic_pso']['w'])
    wo=w.copy();wo[5:7]=0
    masks={'dynamic_pso':decide(x,w),'random':decide(x,lock['models']['dynamic_random']['w']),
        'static':decide(attributes(prev,nodes),lock['models']['prior_pso']['w']),
        'swap':decide(attributes(swap,nodes),w),'no_feed_terms':decide(x,wo)}
    outputs={}
    pavg=pred.mean(0)
    labels=y[ix]
    def quality(p):
        z=p.mean(0)
        return dict(feed_brier=float(np.square(z[:,:,8:]-labels[:,:,14:17]).mean()),
            winner_feed_brier=float(np.square(z[:,:,6]-labels[:,:,9]).mean()),
            direct_brier=float(np.square(z[:,:,4]-labels[:,:,5]).mean()),
            win_brier=float(np.square(z[:,:,3]-labels[:,:,7]).mean()),
            principal_diff_mse=float(np.square(np.diff(z[:,:,1]-labels[:,:,3],axis=1)).mean()))
    report=dict(status='diagnostic',eligible=len(ix),n=len(y),columns=COLS,selected=lock['selected'],
        quality=dict(dynamic=quality(pred),prior=quality(prev),swap=quality(swap)),baseline=totals(y[:,0]),models=outputs,
        zero_principal_diff_mse=float(np.square(np.diff(labels[:,:,3],axis=1)).mean()),promoted=False)
    draws=np.random.default_rng(61277).integers(len(y),size=(10000,len(y)),dtype=np.int32)
    a=y[:,0];b=y[:,1];actual={}
    for name,mask in masks.items():
        ids=ix[mask]
        v=a.copy();v[ids]=b[ids];actual[name]=v
        result=dict(**totals(v),**paired(v,a,draws),flips=len(ids),different_vs_dynamic=int((mask!=masks['dynamic_pso']).sum()))
        for key,cond in [('prevented',v[ids,8]<a[ids,8]),('created',v[ids,8]>a[ids,8]),('unchanged',v[ids,8]==a[ids,8])]:
            result[key]=dict(n=int(cond.sum()),delta=(v-a)[ids[cond]].sum(0).tolist())
        outputs[name]=result
        print(name,len(ids),result['delta'][:14],result['ci100']['principal'],flush=True)
    report['contrasts']={k:paired(actual['dynamic_pso'],v,draws) for k,v in actual.items() if k!='dynamic_pso'}
    report['supply']={}
    for key,j in [('first',0),('second',1)]:
        z=labels[:,j]
        report['supply'][key]=dict(feed=int(z[:,8].sum()),won=int(z[:,9].sum()),potential_up=int(z[:,17].sum()),
          qualification_lost=int(z[:,18].sum()),kongs=int(z[:,13].sum()))
    d=b-a
    report['paired_supply_change']={key:dict(n=int(mask.sum()),delta=d[mask].sum(0).tolist()) for key,mask in [('prevented',d[:,8]<0),('created',d[:,8]>0)]}
    np.savez_compressed(V/'paired.npz',indices=ix,results=y,pred=pred,prior=prev,swap_prediction=swap,**masks)
    atomic_json(V/'report.json',report)
    guard()
if __name__=='__main__':main()
