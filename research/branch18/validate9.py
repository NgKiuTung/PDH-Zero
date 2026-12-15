from select9 import *
import data9
def main():
    setup8()
    lock=read_json(D9/'lock.json')
    assert digest(here/'select9.py')==lock['code'] and digest(D9/'trained.json')==lock['fit']
    assert read_json(here/'fresh9/complete.json')['n']==8192
    plan=read_json(D9/'plan.json')
    assert plan['validation']==digest(Path(__file__)) and plan['lock']==digest(D9/'lock.json')
    nodes,ix,y=data9.dataset('validation')
    _,_,ctx=inputs(None,device)
    raw=old.project(nodes,ctx,False)
    sig=signals(nodes,ctx)
    ps={}
    for mode,(a,b) in lock['params'].items():
        ps[mode]=sigmoid(logits(raw,mode)*a+b)
    f=fields(sig,ps['rare'])
    w=np.array(lock['methods']['bo']['w'])
    w8=read_json(D8/'lock.json')['methods']['bo']['w']
    a,b=lock['params']['rare']
    alt=fields(signals(nodes,ctx,True),sigmoid(logits(old.project(nodes,ctx,True),'rare')*a+b))
    masks=dict(bo=choose(f,w),random=choose(f,lock['methods']['random']['w']),
        uniform=choose(fields(sig,ps['uniform']),lock['methods']['uniform']['w']),
        same_weights_uniform=choose(fields(sig,ps['uniform']),w),
        no_feed=choose(f,w*[1,1,1,1,1,0,1]),no_high=choose(f,w*[1,1,0,1,1,1,0]),
        swap=choose(alt,w),standalone=f[0],branch8=act(sig,w8),branch7=sig[0])
    a=y[:,0];b=y[:,1];results={};values={}
    draws=np.random.default_rng(92011).integers(len(y),size=(5000,len(y)),dtype=np.int32)
    for name,m in masks.items():
        ids=ix[m];v=a.copy();v[ids]=b[ids]
        values[name]=v
        info=eval7.compare(v,a,draws)
        info.update(flips=len(ids),different=int((m!=masks['bo']).sum()),
            lost_to_no_win=int(((a[:,20]>=12)&(v[:,20]==0)).sum()),
            up=int((v[:,3]>a[:,3]).sum()),down=int((v[:,3]<a[:,3]).sum()))
        for label,k in [('created',1),('prevented',-1),('unchanged',0)]:
            rows=ids[(v-a)[ids,8]==k]
            info[label]=dict(n=len(rows),delta=(v-a)[rows].sum(0).tolist())
        results[name]=info
        print(name,len(ids),info['delta'],info['12'],flush=True)
    contrasts={k:eval7.compare(values['bo'],values[k],draws) for k in ('branch8','no_feed','no_high','standalone','uniform')}
    truth=targets(y[ix])[:,0,1].astype(float)
    prior=read_json(D9/'trained.json')['prior'][1]
    pred=dict(rare=ps['rare'][:,0,1],uniform=ps['uniform'][:,0,1],branch8=sig[2][:,0,10],prior=np.full_like(truth,prior))
    measures={}
    for k,v in pred.items():
        top=np.argsort(-v)[:len(v)//10]
        measures[k]=dict(brier=float(((v-truth)**2).mean()),mean=float(v.mean()),hits=int(truth[top].sum()) if k!='prior' else None)
    # Uniformly thin the standalone candidates without replacement to match policy coverage.
    rng=np.random.default_rng(94019)
    pool=ix[masks['standalone']]
    rand=np.stack([rng.choice(pool,size=int(masks['bo'].sum()),replace=False) for _ in range(5000)])
    null={}
    for k,v in dict(lost=(a[:,20]>=12)&(b[:,20]<12),gained=(a[:,20]<12)&(b[:,20]>=12),earned=(b-a)[:,20],principal=(b-a)[:,3],direct=(b-a)[:,1],net=(b-a)[:,6]).items():
        sample=v[rand].sum(1)
        obs=v[ix[masks['bo']]].sum()
        null[k]=dict(observed=int(obs),mean=float(sample.mean()),range=np.quantile(sample,[.025,.975]).tolist(),le=float((sample<=obs).mean()),ge=float((sample>=obs).mean()))
    np.savez_compressed(D9/'paired.npz',ix=ix,y=y,p=ps['rare'],uniform_pred=ps['uniform'],features=f[1],**masks)
    atomic_json(D9/'report.json',dict(n=len(y),eligible=len(ix),columns=COLS+['earned','income_horse','high'],baseline=a.sum(0).tolist(),
        tail=float(np.sort(a[:,6])[:410].mean()),results=results,contrasts=contrasts,null=null,measures=measures,
        supply=y[ix].sum(0).tolist(),potential_loss=int(truth.sum()),promoted=False,device=torch.cuda.get_device_name()))
if __name__=='__main__':main()
