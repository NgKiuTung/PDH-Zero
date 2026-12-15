from parallel import *
F=R/'branch3-512'
def worker(i):
    info=r.worker(P,F,'branch3-fresh',i,8,512)
    d=F/f'shard-{i}'
    assert sum(1 for row in r.checked_rows(d/'parents.jsonl'))==info['parents']==64
    return dict(**info,sha=digest(d/'parents.jsonl'),replays=digest(d/'hands.jsonl.gz'))
if __name__=='__main__':
    identity=r.identity(P)
    assert identity==read_json(D/'plan.json')['identity']
    F.mkdir()
    atomic_json(F/'plan.json',dict(identity=identity,code=digest(Path(__file__)),train='old train 3126',
        evaluation='512 unfiltered fresh parents, no updates or selection',workers=8,
        seeds=[31231,31237,31241],arms=['own','tile','full'],primary='full ensemble paired MSE vs zero and own',
        policy='positive predicted advantage and baseline gap below 0.35, offline only'))
    with ProcessPoolExecutor(8,mp_context=multiprocessing.get_context('spawn')) as pool:
        rows=list(pool.map(worker,range(8)))
    atomic_json(F/'verified.json',dict(shards=rows))
    print('verified',sum(v['parents'] for v in rows),sum(v['hits'] for v in rows))
