from fresh11 import *
from games8 import BatchedSessions,choices,ReplayWriter,supply
from pdh_v2.game.engine import MahjongHand
import numpy as np
O=here/'branch12';D=here/'extra16'
POS=[*range(4),*range(16,20),*range(32,36),48,49]
def hidden(cards,key):
    pool=sorted(set(range(136))-set(cards))
    random.Random(key).shuffle(pool)
    wall=[None]*136
    for i,c in zip(POS,cards,strict=True):wall[i]=c
    return tuple(pool.pop() if c is None else c for c in wall)
@torch.inference_mode()
def infer12(t,states):
    req=t.requests()
    ids=[q.env_index for q in req];seats=[q.view.player for q in req]
    counts=[len(q.view.actions) for q in req]
    obs=torch.from_numpy(np.stack([q.view.observation for q in req]).astype(np.float32))
    feat=torch.from_numpy(np.concatenate([q.view.action_features for q in req]).astype(np.float32))
    z,_,_,h=fast.base.forward_step(obs,states[ids,seats],feat,torch.arange(len(req)).repeat_interleave(torch.tensor(counts)))
    states[ids,seats]=h
    return list(zip(req,z.split(counts)))
def prepare12():
    roots=[];seen={tuple(sorted(c//4 for c in n['cards'])) for s in ['train','test'] for n in read_json(O/s/'nodes.json')['roots']}
    seen.update(tuple(sorted(c//4 for c in n['cards'])) for n in read_json(here/'branch13/test/nodes.json')['roots'])
    seen.update(tuple(sorted(c//4 for c in n['cards'])) for n in read_json(here/'branch14/test/nodes.json')['roots'])
    for f in ('branch15','confirm15'):
        seen.update(tuple(sorted(c//4 for c in n['cards'])) for n in read_json(here/f/'test/nodes.json')['roots'])
    for j in range(100):
        seeds=tuple(derived_seed(j*64+i,'b16-root') for i in range(64))
        table=BatchedSessions(64,0,seeds=seeds)
        states=torch.zeros(64,4,384)
        for q,l in infer12(table,states):
            i=q.env_index;v=q.view
            pair=choices(v,l,0)[:2]
            if len(pair)!=2 or float(l[pair[0]]-l[pair[1]])>=.35:continue
            hand=table.sessions[i].current_hand
            cards=[hand.wall.order[k] for k in POS]
            key=tuple(sorted(c//4 for c in cards))
            if key in seen:continue
            seen.add(key)
            assert v.player==0 and pair[0]==int(l.argmax())
            roots.append(dict(id=len(roots),cards=cards,step=0,left=83,seat=0,indices=pair,
                gap=float(l[pair[0]]-l[pair[1]]),obs=list(map(float,v.observation)),
                history=states[i,0].tolist(),supply=supply(hand.players,0),
                actions=[list(map(float,v.action_features[k])) for k in pair]))
            if len(roots)==256:return roots
    raise RuntimeError('not enough roots')
def play(job):
    shard,rows=job
    folder=D/('train' if shard<0 else 'test')
    path=folder/f'{shard}.jsonl.gz'
    assert not path.exists()
    seeds=tuple(key for root,key in rows for _ in range(2))
    t=BatchedSessions(len(seeds),0,seeds=seeds)
    for i,s in enumerate(t.sessions):
        root,key=rows[i//2]
        wall=hidden(root['cards'],key)
        s.current_hand=MahjongHand(s.current_hand.hand_id,0,wall)
        s.events[0]['wall']=list(wall)
    states=torch.zeros(len(seeds),4,384)
    ends={}
    for step in range(2048):
        assert not (D/'STOP').exists()
        picks={}
        for q,l in infer12(t,states):
            i=q.env_index;v=q.view
            picks[i]=int(l.argmax())
            if step==0:
                root=rows[i//2][0]
                assert np.array_equal(v.observation,root['obs'])
                assert choices(v,l,0)[:2]==root['indices']
                assert np.array_equal([v.action_features[k] for k in root['indices']],root['actions'])
                picks[i]=root['indices'][i%2]
        for h in t.step(picks,drain=True):ends[h.env_index]=h
        if t.all_inactive():break
    assert len(ends)==len(seeds)
    ReplayWriter(path).write_many(tuple(ends[i] for i in range(len(seeds))),update=shard)
    info=dict(shard=shard,sha=digest(path),n=len(rows))
    atomic_json(path.with_suffix('.json'),info)
    print(shard,len(rows),flush=True)
    return info
def main():
    D.mkdir();init8()

    roots=read_json(here/'branch16/test/nodes.json')['roots']

    jobs=[];fps=set()
    with sqlite3.connect((here/'fresh11/registry.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
        seen={r[0] for r in db.execute('select fingerprint from walls')}
    seen.update(read_json(O/'audit.json')['exposures'])
    seen.update(read_json(here/'branch13/audit.json')['exposures'])
    seen.update(read_json(here/'branch14/audit.json')['exposures'])
    for f in ('branch15','confirm15','branch16'):seen.update(read_json(here/f/'audit.json')['exposures'])
    for split,group,K,chunk in [('test',roots,8,64)]:
        (D/split).mkdir()
        rows=[]
        for root in group:
            root['keys']=[derived_seed(root['id']*16+i,'extra16-'+split) for i in range(K)]
            for k in root['keys']:
                fp=wall_fingerprint(hidden(root['cards'],k))
                assert fp not in seen and fp not in fps
                fps.add(fp);rows.append((root,k))
        atomic_json(D/split/'nodes.json',dict(roots=group))
        for j in range(0,len(rows),chunk):jobs.append((len(jobs),rows[j:j+chunk]))
    atomic_json(D/'plan.json',dict(code=digest(Path(__file__)),literature=digest(here/'literature16.md'),history=len(seen),walls=sorted(fps),base=digest(basefile)))
    with ProcessPoolExecutor(6,initializer=init8,mp_context=multiprocessing.get_context('spawn')) as pool:
        data=list(pool.map(play,jobs))
    atomic_json(D/'complete.json',dict(shards=data))
if __name__=='__main__':main()
