from generate21 import *
from audit6 import payment_attribution,SimpleNamespace,DIRECT_CAUSES
import gzip
def times(h,n,principal):
    # Principal by future own discard index. Special liability stays separate.
    out=[0]*7
    if not principal:return out
    seat=n['seat'];acts=h['transcript']['actions'][n['step']:]
    lag=sum(a['player']==seat and a['kind']=='DISCARD' for a in acts)-1
    assert lag>=0
    for p in payment_attribution(SimpleNamespace(**h),seat)['payments']:
        if p['payer']!=seat or p['cause'] not in DIRECT_CAUSES:continue
        j=min(lag,5) if p['cause'] in ['ordinary_discard','discard_multi'] else 6
        out[j]+=p['before_horses']
    assert sum(out)==principal
    return out
def labels(folder):
    b=here/folder
    assert digest(b/'y.npy')==read_json(b/'audit.json')['sha']
    y=np.load(b/'y.npy')[:,0];result=[]
    for p in read_json(b/'complete.json')['shards']:
        f=b/'test'/str(p['shard'])
        assert digest(f/'nodes.json')==p['nodes'] and digest(f/'hands.jsonl.gz')==p['sha']
        with gzip.open(f/'hands.jsonl.gz') as g:
            for n in read_json(f/'nodes.json')['roots']:
                assert len(result)==n['id']
                pair=[]
                for a in range(2):
                    v=y[n['id'],a,3];line=next(g)
                    pair.append(times(json.loads(line) if v else None,n,v))
                result.append(pair)
            assert not g.read()
    z=np.array(result)
    assert np.array_equal(z.sum(-1),y[:,:,3])
    print(folder,z.sum((0,1)),flush=True)
    np.save(D/(folder+'.npy'),z)
folders=['natural18','branch19','branch20','confirm20']
if __name__=='__main__':
    for f in folders:labels(f)
