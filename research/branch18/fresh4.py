from parallel import *
from pdh_v2.branch import collect
from pdh_v2.table.study_contract import derived_seed
F=R/'branch4-1024'
original=collect.choices
def close_pair(view,logits,seed):
    ids=original(view,logits,seed)
    if len(ids)<2 or float(logits[ids[0]]-logits[ids[1]])>=.35:return []
    return ids[:2]
def worker(i):
    collect.choices=close_pair
    info=r.worker(P,F,'branch4-close',i,8,1024)
    d=F/f'shard-{i}'
    assert sum(1 for row in r.checked_rows(d/'parents.jsonl'))==info['parents']==128
    return dict(**info,sha=digest(d/'parents.jsonl'),replays=digest(d/'hands.jsonl.gz'))
if __name__=='__main__':
    identity=r.identity(P)
    assert identity==read_json(D/'plan.json')['identity']
    F.mkdir()
    atomic_json(F/'plan.json',dict(identity=identity,code=digest(Path(__file__)),train='old train 3126 incl third, parent equal',
        evaluation='1024 fresh, one designated seat and phase per hand; first gap <.35, other hands unchanged',
        workers=8,seeds=[41231,41237,41241],primary='balanced ensemble vs baseline: principal, direct, immediate successful supply and winner supply; income, wins, true score and tail guardrails',
        comparators=['defense only','attack only','static swap','no supply term'],
        interpretation='registered train-domain exploratory only. no promotion. no changes to settlement.'))
    with ProcessPoolExecutor(8,mp_context=multiprocessing.get_context('spawn')) as pool:
        rows=list(pool.map(worker,range(8)))
    atomic_json(F/'verified.json',dict(shards=rows))
    print('verified',sum(v['parents'] for v in rows),sum(v['hits'] for v in rows))
