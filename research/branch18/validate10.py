from select10 import *
import data10
def main():
    setup8()
    lock=read_json(D10/'lock.json')
    assert digest(here/'select10.py')==lock['code'] and digest(D10/'trained.json')==lock['fit']
    assert read_json(here/'fresh10/complete.json')['n']==8192
    plan=read_json(D10/'plan.json')
    assert plan['validation']==digest(Path(__file__)) and plan['lock']==digest(D10/'lock.json')
    nodes,ix,y=data10.dataset('validation')
    _,_,ctx=inputs(None,device)
    raw=old.project(nodes,ctx,False)
    sig=signals(nodes,ctx)
    p=predict10(nodes,ctx)
    f=factors(sig,p)
    w=np.array(lock['methods']['bo']['w'])
    lock9=read_json(D9/'lock.json')
    alpha,beta=lock9['params']['rare']
    pred9=sigmoid(logits(raw,'rare')*alpha+beta)
    m9=choose(fields(sig,pred9),lock9['methods']['bo']['w'])
    masks=dict(bo=decide(f,w),random=decide(f,lock['methods']['random']['w']),
        no_feed=decide(f,w*[1,1,1,1,1,0,1,1]),no_gain=decide(f,w*[1,1,0,1,1,1,1,1]),
        no_loss=decide(f,w*[1,1,1,0,1,1,1,1]),no_direct=decide(f,w*[1,1,1,1,0,1,1,1]),
        branch8=f[0],branch7=sig[0],branch9=m9)
    a=y[:,0];b=y[:,1];results={};values={}
    draws=np.random.default_rng(100109).integers(len(y),size=(5000,len(y)),dtype=np.int32)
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
    contrasts={k:eval7.compare(values['bo'],values[k],draws) for k in ('branch8','no_feed','no_gain','no_loss','branch9')}
    truth=targets(y[ix])[:,0,1].astype(float)
    prior=read_json(D10/'trained.json')['prior'][1]
    pred=dict(duel=p[:,0,1],branch9=pred9[:,0,1],branch8=sig[2][:,0,10],prior=np.full_like(truth,prior))
    measures={}
    for k,v in pred.items():
        top=np.argsort(-v)[:len(v)//10]
        measures[k]=dict(brier=float(((v-truth)**2).mean()),mean=float(v.mean()),hits=int(truth[top].sum()) if k!='prior' else None)
    # Preserve exactly the number retained from Branch8 and added outside Branch8.
    rng=np.random.default_rng(100103)
    keep=f[0];add=f[1]&~keep
    def sample_ids(group):
        return np.stack([rng.choice(ix[group],size=int((group&masks['bo']).sum()),replace=False) for _ in range(5000)])
    rand=np.column_stack([sample_ids(keep),sample_ids(add)])
    churn=dict(removed=int((keep&~masks['bo']).sum()),added=int((add&masks['bo']).sum()),pool=int(f[1].sum()))
    null={}
    for k,v in dict(lost=(a[:,20]>=12)&(b[:,20]<12),gained=(a[:,20]<12)&(b[:,20]>=12),earned=(b-a)[:,20],principal=(b-a)[:,3],direct=(b-a)[:,1],net=(b-a)[:,6]).items():
        sample=v[rand].sum(1)
        obs=v[ix[masks['bo']]].sum()
        null[k]=dict(observed=int(obs),mean=float(sample.mean()),range=np.quantile(sample,[.025,.975]).tolist(),le=float((sample<=obs).mean()),ge=float((sample>=obs).mean()))
    np.savez_compressed(D10/'paired.npz',ix=ix,y=y,p=p,features=f[2],pool=f[1],**masks)
    atomic_json(D10/'report.json',dict(n=len(y),eligible=len(ix),columns=COLS+['earned','income_horse','high'],baseline=a.sum(0).tolist(),
        tail=float(np.sort(a[:,6])[:410].mean()),results=results,contrasts=contrasts,null=null,churn=churn,measures=measures,
        supply=y[ix].sum(0).tolist(),potential_loss=int(truth.sum()),promoted=False,device=torch.cuda.get_device_name()))
if __name__=='__main__':main()
