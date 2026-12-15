from generate16 import *
import copy
D=here/'branch17'
def permute(w,f,b,k):
    t=list(w[f:b+1]);random.Random(k).shuffle(t)
    return tuple(w[:f])+tuple(t)+tuple(w[b+1:])
def roots(shard):
    found=[]
    for trial in range(4):
        seeds=tuple(derived_seed(shard*1000+64*trial+i,'b17-prefix') for i in range(64))
        t=BatchedSessions(64,0,seeds=seeds)
        states=torch.zeros(64,4,384)
        for step in range(2048):
            if t.all_inactive():break
            prev=states.clone()
            picks={}
            for q,l in infer12(t,states):
                i=q.env_index;v=q.view;s=t.sessions[i];h=s.current_hand;w=h.wall
                if w.remaining<28:
                    t.active[i]=False;continue
                pair=choices(v,l,0)[:2] if w.remaining<=54 and v.player==i%4 else []
                if len(pair)==2 and float(l[pair[0]]-l[pair[1]])<.35:
                    assert pair[0]==int(l.argmax())
                    node=dict(id=shard*16+len(found),seed=seeds[i],seat=v.player,step=step,left=w.remaining,front=w.front,back=w.back,indices=pair,
                        gap=float(l[pair[0]]-l[pair[1]]),obs=list(map(float,v.observation)),history=states[i,v.player].tolist(),
                        supply=supply(h.players,v.player),actions=[list(map(float,v.action_features[k])) for k in pair])
                    found.append((node,s,prev[i].clone(),t._supply_chains[i]))
                    t.active[i]=False
                    if len(found)==16:return found
                else:picks[i]=int(l.argmax())
            if picks:t.step(picks,drain=True)
    raise RuntimeError('insufficient nodes')
def worker(shard):
    folder=D/'test'/str(shard);folder.mkdir()
    group=roots(shard)
    allkeys=set()
    for start in (0,8):
        batch=group[start:start+8];table=BatchedSessions(128,0)
        states=torch.zeros(128,4,384)
        for i,(root,s,prev,chain) in enumerate(batch):
            w=s.current_hand.wall
            root['keys']=[derived_seed(root['id']*8+j,'b17-mid') for j in range(8)]
            allkeys.add(wall_fingerprint(w.order))
            for j,k in enumerate(root['keys']):
                wall=permute(w.order,w.front,w.back,k)
                allkeys.add(wall_fingerprint(wall))
                for a in range(2):
                    ii=i*16+j*2+a
                    session=copy.deepcopy(s)
                    session.current_hand.wall.order=wall;session.events[0]['wall']=list(wall)
                    session.seed=k;session.wall_rng=random.Random(k);session.horse_rng=random.Random(k^0x5A17A11)
                    table.sessions[ii]=session;table._supply_chains[ii]=copy.deepcopy(chain);states[ii]=prev
        ends={}
        for step in range(2048):
            assert not (D/'STOP').exists()
            picks={}
            for q,l in infer12(table,states):
                i=q.env_index;v=q.view
                picks[i]=int(l.argmax())
                if step==0:
                    root=batch[i//16][0]
                    assert v.player==root['seat'] and np.array_equal(v.observation,root['obs'])
                    assert np.array_equal([v.action_features[k] for k in root['indices']],root['actions'])
                    assert choices(v,l,0)[:2]==root['indices']
                    picks[i]=root['indices'][i%2]
            for h in table.step(picks,drain=True):ends[h.env_index]=h
            if table.all_inactive():break
        assert len(ends)==128
        ReplayWriter(folder/'hands.jsonl.gz').write_many(tuple(ends[i] for i in range(128)),update=shard)
    assert len(allkeys)==144
    atomic_json(folder/'nodes.json',dict(roots=[a[0] for a in group]))
    proof=dict(shard=shard,sha=digest(folder/'hands.jsonl.gz'),nodes=digest(folder/'nodes.json'),keys=sorted(allkeys))
    atomic_json(folder/'proof.json',proof)
    print(shard,flush=True)
    return proof
def main():
    D.mkdir();(D/'test').mkdir()
    with sqlite3.connect((here/'fresh11/registry.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
        seen={r[0] for r in db.execute('select fingerprint from walls')}
    for name in ['branch12','branch13','branch14','branch15','confirm15','branch16','extra16']:
        seen.update(read_json(here/name/'audit.json')['exposures'])
    atomic_json(D/'plan.json',dict(code=digest(Path(__file__)),literature=digest(here/'literature17.md'),base=digest(basefile),history=len(seen)))
    with ProcessPoolExecutor(6,initializer=init8,mp_context=multiprocessing.get_context('spawn')) as pool:
        proofs=list(pool.map(worker,range(24)))
    for proof in proofs:
        assert not seen.intersection(proof['keys'])
        seen.update(proof['keys'])
    atomic_json(D/'complete.json',dict(shards=proofs))
if __name__=='__main__':main()
