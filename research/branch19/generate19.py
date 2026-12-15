from generate18 import *
import generate18 as gen
D=here/'branch19'
def freshroots(shard):
    found=[]
    for trial in range(16):
        seeds=tuple(derived_seed(shard*1024+64*trial+i,'b19-natural') for i in range(64))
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
                if len(pair)==2 and (shard<256 or len({v.observation[v.actions[a].tiles[0]//4]>=.5 for a in pair})==2) and float(l[pair[0]]-l[pair[1]])<.35:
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
    group=freshroots(shard)
    table=BatchedSessions(32,0);states=torch.zeros(32,4,384)
    keys=[]
    for i,(root,s,prev,chain) in enumerate(group):
        root.update(id=shard*16+i,keys=[root['seed']],changed=[False],agreement=[None])
        keys.append(wall_fingerprint(s.current_hand.wall.order))
        for j in [2*i,2*i+1]:
            table.sessions[j]=copy.deepcopy(s);states[j]=prev;table._supply_chains[j]=copy.deepcopy(chain)
    ends={}
    for step in range(2048):
        assert not (D/'STOP').exists()
        picks={}
        for q,l in infer12(table,states):
            i=q.env_index
            if step==0:
                n=group[i//2][0]
                assert np.array_equal(q.view.observation,n['obs']) and choices(q.view,l,0)[:2]==n['indices']
                picks[i]=n['indices'][i%2]
            else:picks[i]=int(l.argmax())
        for h in table.step(picks,drain=True):ends[h.env_index]=h
        if table.all_inactive():break
    ReplayWriter(folder/'hands.jsonl.gz').write_many(tuple(ends[i] for i in range(32)),update=shard)
    atomic_json(folder/'nodes.json',dict(roots=[a[0] for a in group]))
    return dict(shard=shard,sha=digest(folder/'hands.jsonl.gz'),nodes=digest(folder/'nodes.json'),keys=keys)
def main():
    D.mkdir();(D/'test').mkdir()
    atomic_json(D/'plan.json',dict(code=digest(Path(__file__)),lock=digest(gen.D/'lock.json'),n=4096,protocol=digest(here/"literature19.md")))
    with sqlite3.connect((here/'fresh11/registry.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
        seen={r[0] for r in db.execute('select fingerprint from walls')}
    for name in ['branch12','branch13','branch14','branch15','confirm15','branch16','extra16','branch17','branch18','natural18']:
        seen.update(read_json(here/name/'audit.json')['exposures'])
    with ProcessPoolExecutor(6,initializer=init8,mp_context=multiprocessing.get_context('spawn')) as pool:
        proofs=list(pool.map(worker,range(256)))
    for p in proofs:
        assert len(set(p['keys']))==16 and not seen.intersection(p['keys'])
        seen.update(p['keys'])
    atomic_json(D/'complete.json',dict(shards=proofs))
if __name__=='__main__':main()
