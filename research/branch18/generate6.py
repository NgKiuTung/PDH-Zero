"""Frozen RC4.1 batched paired gameplay. Never fit before all splits verified."""
from parallel import *
import json,zipfile,hashlib,gzip,copy
from pdh_v2.rollout import BatchedSessions
from pdh_v2.rollout.vector_env import EnvDecision
from pdh_v2.branch.collect import choices,settlement,supply,ReplayWriter
from pdh_v2.training.wall_registry import wall_fingerprint
from pdh_v2.game.actions import ActionKind
from pdh_v2.table.study_contract import derived_seed
from pdh_v2.observation.encoder import ACTION_KIND_INDEX
import numpy as np
Z=R/'PDH-40960-walls-v1.zip'
B=R/'branch6-40960'
sizes={'train':24576,'selection':8192,'validation':8192}
roles=dict(train='train',selection='development',validation='heldout')
W=8
batch=64
chunk=256
def prepare():
    global base
    torch.set_num_threads(1)
    r.native.configure('cpp')
    base=r.load_baseline(P/r.BASE,torch.device('cpu')).requires_grad_(False).eval()

@torch.inference_mode()
def games(records,store,split,folder):
    n=len(records)
    owner=B.name+'-'+split
    role=roles[split]
    seeds=tuple(row['seed'] for row in records)
    store.reserve_initial(seeds,owner,role)
    table=BatchedSessions(n,0,seeds=seeds)
    for s,row in zip(table.sessions,records):
        assert list(s.current_hand.wall.order)==row['wall'] and s.current_hand.wall.remaining==83
    states=torch.zeros(2*n,4,384)
    forks={};ends={}
    for step in range(2048):
        req=table.requests()
        if not req:break
        ids=[q.env_index for q in req]
        seats=[q.view.player for q in req]
        counts=[len(q.view.actions) for q in req]
        obs=torch.tensor([q.view.observation for q in req],dtype=torch.float32)
        feats=torch.tensor([a for q in req for a in q.view.action_features],dtype=torch.float32)
        owners=torch.arange(len(req)).repeat_interleave(torch.tensor(counts))
        logits,_,_,st=base.forward_step(obs,states[ids,seats],feats,owners)
        states[ids,seats]=st
        picks={}
        for q,l in zip(req,logits.split(counts)):
            i=q.env_index;v=q.view
            picks[i]=int(l.argmax())
            if i>=n or i in forks:continue
            row=records[i];idx=row['id']
            if v.player!=idx%4:continue
            hand=table.sessions[i].current_hand
            left=hand.wall.remaining
            band=0 if left>54 else 1 if left>=28 else 2
            if band!=idx%3:continue
            pair=choices(v,l,derived_seed(row['seed'],'third'))[:2]
            if len(pair)!=2 or float(l[pair[0]]-l[pair[1]])>=.35:continue
            assert picks[i]==pair[0]
            j=table.count
            table.sessions.append(copy.deepcopy(table.sessions[i]))
            table.active.append(True)
            table._supply_chains[j]=copy.deepcopy(table._supply_chains[i])
            table._views[j]=EnvDecision(j,q.hand_id,v)
            states[j]=states[i]
            picks[j]=pair[1]
            forks[i]=(j,dict(step=step,seat=v.player,band=band,left=left,indices=pair,
               gap=float(l[pair[0]]-l[pair[1]]),obs=list(map(float,v.observation)),
               history=states[i,v.player].tolist(),supply=supply(hand.players,v.player),
               actions=[list(map(float,v.action_features[k])) for k in pair]))
        for term in table.step(picks,drain=True):ends[term.env_index]=term
    assert len(ends)==table.count and table.all_inactive()
    out=[]
    for i,row in enumerate(records):
        idx=row['id'];seat=idx%4
        hands=[ends[i]];node=None
        if i in forks:
            j,node=forks[i];hands.append(ends[j])
            node['labels']=[settlement(h,seat) for h in hands]
        for k,h in enumerate(hands):
            store.terminal_callback(owner,role,f'{owner}:{k}')(h)
        out.append(dict(seed=row['seed'],id=idx,seat=seat,phase=idx%3,node=node,
            digests=[h.transcript.state_sha256 for h in hands]))
        ReplayWriter(folder/'hands.jsonl.gz').write_many(tuple(hands),update=row['seed'])
    with (folder/'parents.jsonl').open('a') as f:
        for row in out:print(json.dumps(row,separators=(',',':')),file=f)

def run(job):
    split,i,rows=job
    folder=B/split/f'shard-{i:03}'
    folder.mkdir(parents=True)
    start=time.monotonic()
    with ExposureStore(P/r.REGISTRY) as store:
        store.require_known_history()
        for j in range(0,len(rows),batch):
            if (B/'STOP').exists():raise RuntimeError('stop')
            games(rows[j:j+batch],store,split,folder)
    p=folder/'parents.jsonl'
    hits=0
    for k,(row,src) in enumerate(zip(r.checked_rows(p),rows,strict=True),1):
        assert row['seed']==src['seed'] and row['id']==src['id']
        hits+=int(row['node'] is not None)
    assert k==len(rows)
    info=dict(split=split,shard=i,parents=k,branches=hits,sha=digest(p),replays=digest(folder/'hands.jsonl.gz'),seconds=time.monotonic()-start)
    atomic_json(folder/'verified.json',info)
    print(split,i,k,hits,round(info['seconds'],1),flush=True)
    return info

def main():
    identity=r.identity(P)
    assert digest(Z)==read_json(R/'cloudwallcheck.json')['sha256']
    B.mkdir(exist_ok=True)
    assert not any((B/x).exists() for x in sizes)
    plan=dict(code=digest(Path(__file__)),identity=identity,archive=digest(Z),groups=sizes,workers=W,batch=batch,
        policy='RC4.1 batched FP32 first gap <0.35, seat=id%4, phase=id%3, same wall paired second discard; no fit before complete')
    atomic_json(B/'plan-v2.json',plan)
    seen=set();jobs=[]
    with zipfile.ZipFile(Z) as z:
        for split,n in sizes.items():
            rows=[json.loads(l) for l in z.open(split+'.jsonl')]
            assert len(rows)==n
            for i,v in enumerate(rows):
                key=wall_fingerprint(v['wall'])
                assert key not in seen and v['id']==i
                seen.add(key)
            for i in range(0,n,chunk):jobs.append((split,i//chunk,rows[i:i+chunk]))
    before=time.monotonic()
    with ProcessPoolExecutor(W,initializer=prepare,mp_context=multiprocessing.get_context('spawn')) as pool:
        results=list(pool.map(run,jobs))
    assert r.identity(P)==identity and digest(Path(__file__))==plan['code']
    assert sum(v['parents'] for v in results)==40960
    atomic_json(B/'complete.json',dict(shards=results,seconds=time.monotonic()-before,parents=len(seen)))
if __name__=='__main__':main()
