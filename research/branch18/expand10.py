from select10 import *
def expand(f,w):
    return f[0]|(f[1]&(f[2]@np.array(w[:6])>w[7]))
def main():
    setup8()
    assert not (D10/'expand.json').exists()
    nodes,ix,y=load8('selection')
    _,_,ctx=inputs(None,device)
    f=factors(signals(nodes,ctx),predict10(nodes,ctx))
    s=ix<6144
    methods=read_json(D10/'lock.json')['methods']
    b=methods['bo']['base']
    records=[]
    for method in methods.values():
        for r in method['records']:
            m=expand(f,r['w'])
            records.append(dict(**evaluate(y[:6144],ix[s],m[s]),w=r['w']))
    good=[i for i,r in enumerate(records) if ok(r,b) and r['n']>=b['n']+10]
    valid=good or [i for i,r in enumerate(records) if b['n']+10<=r['n']<=1.1*b['n']] or list(range(len(records)))
    best=max(valid,key=lambda i:(min(robust(records[i])-robust(b)),sum(robust(records[i])-robust(b))))
    w=records[best]['w']
    test=evaluate(y[6144:],ix[~s]-6144,expand(f,w)[~s])
    print(len(good),records[best],test,flush=True)
    atomic_json(D10/'expand.json',dict(code=digest(Path(__file__)),w=w,feasible=len(good),best=best,records=records,test=test,passed=bool(good and ok(test,methods['bo']['reference'])),diagnostic=True))
if __name__=='__main__':main()
