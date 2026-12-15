from generate18 import *
from pdh_v2.training.wall_registry import exposed_walls
from pdh_v2.replay import HandTranscript,replay_hand
from audit6 import measure
import gzip
def inspect18(proof):
    folder=D/'test'/str(proof['shard'])
    p=folder/'hands.jsonl.gz'
    assert digest(p)==proof['sha'] and digest(folder/'nodes.json')==proof['nodes']
    hashes=set(proof['keys']);ys=[]
    with gzip.open(p) as stream:
        for n in read_json(folder/'nodes.json')['roots']:
            full=list(range(136));random.Random(n['seed']).shuffle(full)
            assert wall_fingerprint(full) in hashes
            prefix=None;group=[]
            for k in n['keys']:
                wall=tuple(full) if not group else None

                pair=[]
                for j in range(2):
                    h=json.loads(next(stream));t=h['transcript']
                    if wall is None:wall=tuple(t['wall'])
                    assert sorted(wall)==list(range(136)) and wall_fingerprint(wall) in hashes
                    assert tuple(t['wall'])==wall and h['audit']['session_seed']==k
                    acts=t['actions'];s=n['step'];seat=n['seat']
                    if prefix is None:prefix=acts[:s]
                    assert acts[:s]==prefix and acts[s]['player']==seat and acts[s]['kind']=='DISCARD'
                    assert acts[s]['tiles'][0]//4==np.argmax(n['actions'][j][7:41])
                    replay_hand(HandTranscript.from_json(json.dumps(t).encode()))
                    hashes.update(wall_fingerprint(w) for _,w in exposed_walls(t,h['audit']))
                    row=measure(h,seat,n)+train7.income(h,seat)
                    assert sum(h['receipt'])==0 and row[6]==h['receipt'][seat] and row[0]==sum(row[20:22])
                    pair.append(row)
                group.append(pair)
            ys.append(group)
        assert not stream.read()
    return hashes,ys
def main():
    assert (D/'lock.json').exists()
    assert read_json(D/'plan.json')['code']==digest(here/'generate18.py')
    proofs=read_json(D/'complete.json')['shards']
    walls=set();values=[]
    with ProcessPoolExecutor(5,mp_context=multiprocessing.get_context('spawn')) as pool:
        for hashes,ys in pool.map(inspect18,proofs):
            walls.update(hashes);values.extend(ys)
    y=np.array(values);assert y.shape==(640,4,2,23)
    np.save(D/'y.npy',y)
    atomic_json(D/'audit.json',dict(sha=digest(D/'y.npy'),replayed=5120,exposures=sorted(walls)))
    print('PASS',y.shape)
if __name__=='__main__':main()
