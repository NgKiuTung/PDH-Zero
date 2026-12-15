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
        obs=torch.from_numpy(np.stack([q.view.observation for q in req]).astype(np.float32))
        feats=torch.from_numpy(np.concatenate([q.view.action_features for q in req]).astype(np.float32))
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

