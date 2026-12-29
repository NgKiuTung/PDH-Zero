from generate18 import *
import generate18 as gen
D=here/'branch21'
def freshroots(shard):
    lo,hi=(42,54) if shard<64 else (28,41)
    found=[]
    for trial in range(16):
        seeds=tuple(derived_seed(shard*1024+64*trial+i,'b21-natural') for i in range(32))
        t=BatchedSessions(32,0,seeds=seeds)
        states=torch.zeros(32,4,384)
        for step in range(2048):
            if t.all_inactive():break
            prev=states.clone()
            picks={}
            for q,l in infer12(t,states):
                i=q.env_index;v=q.view;s=t.sessions[i];h=s.current_hand;w=h.wall
                if w.remaining<lo:
                    t.active[i]=False;continue
                pair=choices(v,l,0)[:2] if w.remaining<=hi and v.player==i%4 else []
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
def rescue(v,l):
    pair=choices(v,l,0)[:2]
    if len(pair)!=2 or float(l[pair[0]]-l[pair[1]])>=.35:return None
    a,b=pair
    i,j=[v.actions[k].tiles[0]//4 for k in pair]
    u,w=[np.asarray(v.action_features[k]) for k in pair]
    obs=v.observation
    if obs[i]<.5<=obs[j] or max(w[46:54])<max(u[46:54])-.05 or (w[66:70]>u[66:70]).any():return None
    def public(t):return sum(obs[68+102*r+t] for r in range(4))
    return b if public(j)>public(i) else None
def worker(shard):
    folder=D/'test'/str(shard);folder.mkdir()
    batch=freshroots(shard)
    keys=set();table=BatchedSessions(192,0);states=torch.zeros(192,4,384)
    for i,(root,s,prev,chain) in enumerate(batch):
        w=s.current_hand.wall
        root['keys']=[root['seed']]+[derived_seed(root['id']*3+j,'b21-mid') for j in [1,2]]
        root['trigger']=[-1]*6
        for j,key in enumerate(root['keys']):
            wall=permute(w.order,w.front,w.back,key) if j else w.order
            keys.add(wall_fingerprint(wall))
            for a in range(4):
                ii=i*12+j*4+a
                session=copy.deepcopy(s)
                session.current_hand.wall.order=wall;session.events[0]['wall']=list(wall)
                if j:
                    session.seed=key;session.wall_rng=random.Random(key);session.horse_rng=random.Random(key^0x5A17A11)
                table.sessions[ii]=session;table._supply_chains[ii]=copy.deepcopy(chain);states[ii]=prev
    ends={};times=[0]*192
    for step in range(2048):
        assert not (D/'STOP').exists()
        picks={}
        for q,l in infer12(table,states):
            i=q.env_index;v=q.view;n=batch[i//12][0]
            picks[i]=int(l.argmax())
            if step==0:
                assert v.player==n['seat'] and np.array_equal(v.observation,n['obs'])
                assert np.array_equal([v.action_features[k] for k in n['indices']],n['actions'])
                assert choices(v,l,0)[:2]==n['indices']
                picks[i]=n['indices'][(i%4)//2]
            elif i%2 and v.player==n['seat'] and times[i]<2 and v.actions[picks[i]].kind.value=='DISCARD':
                times[i]+=1
                b=rescue(v,l)
                if b is not None:
                    picks[i]=b;times[i]=3;n['trigger'][(i%12)//2]=step
        for h in table.step(picks,drain=True):ends[h.env_index]=h
        if table.all_inactive():break
    assert len(ends)==192 and len(keys)==48
    ReplayWriter(folder/'hands.jsonl.gz').write_many(tuple(ends[i] for i in range(192)),update=shard)
    atomic_json(folder/'nodes.json',dict(roots=[a[0] for a in batch]))
    return dict(shard=shard,sha=digest(folder/'hands.jsonl.gz'),nodes=digest(folder/'nodes.json'),keys=sorted(keys))
def main():
    D.mkdir();(D/'test').mkdir()
    atomic_json(D/'plan.json',dict(code=digest(Path(__file__)),lock=digest(here/'branch20/lock.json'),n=2048,protocol=digest(here/"literature21.md")))
    with sqlite3.connect((here/'fresh11/registry.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
        seen={r[0] for r in db.execute('select fingerprint from walls')}
    for name in ['branch12','branch13','branch14','branch15','confirm15','branch16','extra16','branch17','branch18','natural18','branch19','branch20','confirm20']:
        seen.update(read_json(here/name/'audit.json')['exposures'])
    with ProcessPoolExecutor(6,initializer=init8,mp_context=multiprocessing.get_context('spawn')) as pool:
        proofs=list(pool.map(worker,range(128)))
    for p in proofs:
        assert len(set(p['keys']))==48 and not seen.intersection(p['keys'])
        seen.update(p['keys'])
    atomic_json(D/'complete.json',dict(shards=proofs))
if __name__=='__main__':main()
