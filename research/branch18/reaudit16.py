from model16 import *
from extra16 import D
from pdh_v2.training.wall_registry import exposed_walls
from collections import Counter
def inspect(job):
    i,split=job
    f=D/split/f'{i}.jsonl.gz'
    assert digest(f)==read_json(f.with_suffix('.json'))['sha']
    hashes=set();n=0
    with gzip.open(f) as stream:
        for line in stream:
            h=json.loads(line);t=h['transcript']
            replay_hand(HandTranscript.from_json(json.dumps(t).encode()))
            hashes.update(wall_fingerprint(wall) for _,wall in exposed_walls(t,h['audit']))
            n+=1
    return hashes,n
def main():
    plan=read_json(D/'plan.json')
    assert len(set(plan['walls']))==2048
    roots=set()
    for split in ['test']:
        for r in read_json(D/split/'nodes.json')['roots']:
            roots.add(tuple(sorted(c//4 for c in r['cards'])))
    assert len(roots)==256
    allwalls=set();n=0
    with ProcessPoolExecutor(4,mp_context=multiprocessing.get_context('spawn')) as pool:
        for hashes,count in pool.map(inspect,[(i,'test') for i in range(32)]):
            allwalls.update(hashes);n+=count
    assert n==4096 and set(plan['walls'])<=allwalls
    old={tuple(sorted(c//4 for c in r['cards'])) for s in ['train','test'] for r in read_json(O/s/'nodes.json')['roots']}
    old.update(tuple(sorted(c//4 for c in r['cards'])) for r in read_json(here/'branch13/test/nodes.json')['roots'])
    old.update(tuple(sorted(c//4 for c in r['cards'])) for r in read_json(here/'branch14/test/nodes.json')['roots'])
    assert not allwalls.intersection(read_json(here/'branch14/audit.json')['exposures'])
    for f in ('branch15','confirm15'):
        old.update(tuple(sorted(c//4 for c in r['cards'])) for r in read_json(here/f/'test/nodes.json')['roots'])
        assert not allwalls.intersection(read_json(here/f/'audit.json')['exposures'])
    assert not allwalls.intersection(read_json(here/"branch16/audit.json")["exposures"])
    assert not old.intersection(roots)
    assert not allwalls.intersection(read_json(here/'branch13/audit.json')['exposures'])
    assert not allwalls.intersection(read_json(O/'audit.json')['exposures'])
    atomic_json(D/'audit.json',dict(replayed=n,exposures=sorted(allwalls)))
    print('PASS',n,len(allwalls))
if __name__=='__main__':main()
