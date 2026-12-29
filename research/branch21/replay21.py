from labels21 import *
from pdh_v2.training.wall_registry import exposed_walls
from pdh_v2.replay import HandTranscript,replay_hand
from audit6 import measure
def inspect(proof):
    folder=D/'test'/str(proof['shard'])
    p=folder/'hands.jsonl.gz'
    assert digest(p)==proof['sha'] and digest(folder/'nodes.json')==proof['nodes']
    keys=set();extra=set();ys=[]
    with gzip.open(p) as stream:
        for n in read_json(folder/'nodes.json')['roots']:
            full=list(range(136));random.Random(n['seed']).shuffle(full)
            prefix=None;group=[]
            for world,k in enumerate(n['keys']):
                wall=permute(full,n['front'],n['back'],k) if world else tuple(full)
                assert sorted(wall)==list(range(136))
                keys.add(wall_fingerprint(wall))
                quartet=[]
                for j in range(4):
                    h=json.loads(next(stream));t=h['transcript']
                    assert t['dealer']==0 and tuple(t['wall'])==wall and h['audit']['session_seed']==k
                    acts=t['actions'];s=n['step'];seat=n['seat']
                    if prefix is None:prefix=acts[:s]
                    assert acts[:s]==prefix and acts[s]['player']==seat and acts[s]['kind']=='DISCARD'
                    assert acts[s]['tiles'][0]//4==np.argmax(n['actions'][j//2][7:41])
                    if not j%2:control=acts;reference=h
                    else:
                        step=n['trigger'][world*2+j//2]
                        if step<0:
                            if acts!=control:
                                assert len(acts)==len(control)
                                diff=[q for q in range(len(acts)) if acts[q]!=control[q]]
                                assert len(diff)==1
                                q=diff[0]
                                assert acts[q]['kind']=='DISCARD' and all(r['kind']=='PASS' for r in acts[q+1:])
                                assert {**acts[q],'tiles':control[q]['tiles']}==control[q]
                                assert acts[q]['tiles'][0]//4==control[q]['tiles'][0]//4
                                assert h['draw'] and reference['draw'] and h['audit']==reference['audit']
                                assert h['receipt']==reference['receipt']
                                print('Equivalent final discard',n['id'],world,j,q,acts[q],control[q],flush=True)
                        else:
                            q=s+step
                            assert acts[:q]==control[:q] and acts[q]['player']==seat and acts[q]['kind']==control[q]['kind']=='DISCARD'
                            assert acts[q]['tiles'][0]//4!=control[q]['tiles'][0]//4
                            assert sum(a['player']==seat and a['kind']=='DISCARD' for a in acts[s+1:q+1]) in (1,2)
                    replay_hand(HandTranscript.from_json(json.dumps(t).encode()))
                    extra.update(wall_fingerprint(w) for _,w in exposed_walls(t,h['audit']))
                    row=measure(h,seat,n)+train7.income(h,seat)
                    assert sum(h['receipt'])==0 and row[6]==h['receipt'][seat] and row[0]==sum(row[20:22])
                    row+=times(h,n,row[3])
                    if j%2 and step<0:assert row==quartet[-1]
                    quartet.append(row)
                group.append(quartet)
            ys.append(group)
        assert not stream.read()
    assert keys==set(proof['keys'])
    return keys|extra,ys
def main():
    lock=read_json(D/'lock.json')
    assert all(digest(here/f)==v for f,v in lock['code'].items())
    assert lock['decision']==digest(D/'decision.npz')
    assert read_json(D/'plan.json')['code']==digest(here/'generate21.py')
    proofs=read_json(D/'complete.json')['shards']
    walls=set();values=[]
    with ProcessPoolExecutor(5,mp_context=multiprocessing.get_context('spawn')) as pool:
        for hashes,ys in pool.map(inspect,proofs):
            walls.update(hashes);values.extend(ys)
    y=np.array(values);assert y.shape==(2048,3,4,30)
    np.save(D/'y.npy',y)
    atomic_json(D/'audit.json',dict(auditor=digest(Path(__file__)),sha=digest(D/'y.npy'),replayed=24576,exposures=sorted(walls)))
    print('PASS',y.shape)
if __name__=='__main__':main()
