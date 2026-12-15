from bo7 import *
def compare(v,a,draws):
    d=v-a
    res=dict(total=v.sum(0).tolist(),delta=d.sum(0).tolist())
    res['ci100']={}
    for j in [0,1,3,6,7,20,22]:
        s=np.concatenate([d[:,j][part].mean(1) for part in np.array_split(draws,20)])
        res['ci100'][(COLS+['income_base','income_horse','high'])[j]]=np.quantile(s*100,[.025,.975]).tolist()
    for k in (1,8,12,16):
        hi=(a[:,20]>=k);after=(v[:,20]>=k)
        res[str(k)]=dict(previous=int(hi.sum()),now=int(after.sum()),lost=int((hi&~after).sum()),added=int((~hi&after).sum()),
            lost_base=int(a[hi&~after,20].sum()),added_base=int(v[~hi&after,20].sum()))
    res['tail']=float(np.sort(v[:,6])[:410].mean())
    res['phase']=[d[i::3].sum(0).tolist() for i in range(3)]
    return res
def main():
    initgpu()
    lock=read_json(H/'lock.json')
    assert lock['code']==digest(R/'bo7.py') and lock['trained']==digest(T/'done.json')
    assert read_json(H/'complete.json')['n']==8192
    atomic_json(H/'validation-plan.json',dict(code=digest(Path(__file__)),lock=digest(H/'lock.json'),arms=['bo','random','no protection','swap','previous','previous+veto'],veto='remove previous recommendations when predicted base income, high or win drop past fixed opportunity guard'))
    nodes,ix,y=dataset('validation')
    _,_,ctx=r.inputs(P,device)
    x,prev,p=info(nodes,ctx)
    z,_,_=info(nodes,ctx,True)
    w=lock['arms']['bo']['w']
    protect=(x[:,2]>=-.005)&(x[:,0]>=0)&(x[:,1]>=0)
    masks=dict(bo=policy(x,w),random=policy(x,lock['arms']['random']['w']),unprotected=policy(x,w,False),
               swap=policy(z,w),previous=prev,veto=prev&protect)
    a=y[:,0];b=y[:,1]
    draws=np.random.default_rng(719).integers(len(a),size=(5000,len(a)),dtype=np.int32)
    report=dict(selected=lock['selected'],columns=COLS+['income_base','income_horse','high'],n=len(a),eligible=len(ix),
        baseline=a.sum(0).tolist(),tail=float(np.sort(a[:,6])[:410].mean()),results={},contrasts={})
    values={}
    for name,m in masks.items():
        ids=ix[m];v=a.copy();v[ids]=b[ids]
        values[name]=v
        result=compare(v,a,draws)
        result.update(flips=len(ids),different_from_bo=int((m!=masks['bo']).sum()))
        for label,mask in [('created',v[ids,8]>a[ids,8]),('prevented',v[ids,8]<a[ids,8]),('unchanged',v[ids,8]==a[ids,8])]:
            result[label]=dict(n=int(mask.sum()),delta=(v-a)[ids[mask]].sum(0).tolist())
        report['results'][name]=result
        print(name,len(ids),result['delta'],result['12'],flush=True)
    for name in ['previous','random','unprotected']:
        report['contrasts'][name]=compare(values['bo'],values[name],draws)
    event=(y[ix,0,22]>0)&(y[ix,1,22]==0)
    report['loss_brier']=float(np.mean((event-p[:,0,8])**2))
    report['loss_constant_brier']=float(np.mean((event-486/35762)**2))
    report['high_lost_if_all_switch']=int(event.sum())
    report['supply_first_second']=y[ix].sum(0).tolist()
    np.savez_compressed(H/'paired.npz',results=y,indices=ix,estimates=p,**masks)
    atomic_json(H/'report.json',report)
if __name__=='__main__':main()
