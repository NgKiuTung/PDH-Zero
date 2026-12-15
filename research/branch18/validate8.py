from select8 import *
def main():
    setup8()
    lock=read_json(D8/'lock.json')
    assert digest(here/'select8.py')==lock['code'] and digest(D8/'trained.json')==lock['fit']
    assert read_json(V/'complete.json')['n']==8192
    atomic_json(D8/'validation-plan.json',dict(code=digest(Path(__file__)),lock=digest(D8/'lock.json'),primary='bo',repetitions=5000,
         standalone='same locked parameters; retain guard against principal increase and expected earnings drop; omit Branch7 gate. Diagnostic only.'))
    nodes,ix,y=load8('fresh')
    _,_,ctx=inputs(None,device)
    sig=signals(nodes,ctx)
    static=signals(nodes,ctx,True)
    w=lock['methods']['bo']['w']
    ref,x,p,_=sig
    standalone=(x@np.array(w)>0)&(x[:,0]>=0)&(x[:,1]>=0)&(x[:,2]>=0)
    masks=dict(bo=act(sig,w),random=act(sig,lock['methods']['random']['w']),swap=act(static,w),no_feed=act(sig,w,False),branch7=ref,standalone=standalone)
    a=y[:,0];b=y[:,1];results={};actual={}
    draws=np.random.default_rng(811007).integers(len(y),size=(5000,len(y)),dtype=np.int32)
    def grouped(v,base,ids):
        diff=v-base
        out={}
        for name,m in [('created',diff[ids,8]>0),('prevented',diff[ids,8]<0),('unchanged',diff[ids,8]==0)]:
            out[name]=dict(n=int(m.sum()),delta=diff[ids[m]].sum(0).tolist())
        return out
    for name,m in masks.items():
        ids=ix[m]
        v=a.copy();v[ids]=b[ids]
        actual[name]=v
        report=eval7.compare(v,a,draws)
        report.update(flips=len(ids),different_from_bo=int((m!=masks['bo']).sum()),supply=grouped(v,a,ids),
          lost_to_no_win=int(((a[:,20]>=12)&(v[:,20]==0)).sum()),up=int((v[:,3]>a[:,3]).sum()),down=int((v[:,3]<a[:,3]).sum()))
        results[name]=report
        print(name,len(ids),report['delta'],report['12'],flush=True)
    contrasts={k:eval7.compare(actual['bo'],actual[k],draws) for k in ('branch7','swap','no_feed','standalone')}
    truth=(a[ix,20]>=12)&(b[ix,20]<12)
    report=dict(selected=lock['selected'],gpu=torch.cuda.get_device_name(),n=len(y),eligible=len(ix),columns=COLS+['earned','income_horse','high'],
        baseline=a.sum(0).tolist(),tail=float(np.sort(a[:,6])[:410].mean()),results=results,contrasts=contrasts,
        supply=y[ix].sum(0).tolist(),potential_loss=int(truth.sum()),loss_brier=float(((truth-p[:,0,10])**2).mean()),
        prior_brier=float(((truth-486/35762)**2).mean()),max_reserved=torch.cuda.max_memory_reserved(),promoted=False)
    np.savez_compressed(D8/'paired.npz',y=y,ix=ix,p=p,signals=x,**masks)
    atomic_json(D8/'report.json',report)
if __name__=='__main__':main()
