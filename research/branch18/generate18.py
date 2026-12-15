from generate16 import *
import copy
D=here/'branch18'
def permute(w,f,b,k):
    t=list(w[f:b+1]);random.Random(k).shuffle(t)
    return tuple(w[:f])+tuple(t)+tuple(w[b+1:])
def roots(shard):
    found=[]
    for trial in range(16):
        seeds=tuple(derived_seed(shard*1000+64*trial+i,'b18-prefix') for i in range(64))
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
                if len(pair)==2 and (shard<32 or len({v.observation[v.actions[a].tiles[0]//4]>=.5 for a in pair})==2) and float(l[pair[0]]-l[pair[1]])<.35:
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

    from pdh_v2.replay.transcript import _action_from_data
    table=BatchedSessions(128,0)
    states=torch.zeros(128,4,384)
    alt=BatchedSessions(48,0)
    mem=torch.zeros(48,4,384)
    prefixes=[];match=[0]*48;count=[0]*48
    for i,(root,s,prev,chain) in enumerate(group):
        h=s.current_hand;w=h.wall
        acts=[_action_from_data(e['action']) for e in h.events if e['event']=='ACTION']
        assert len(acts)==root['step']
        root['keys']=[root['seed']]+[derived_seed(root['id']*4+j,'b18-mid') for j in range(1,4)]
        root['changed']=[];root['agreement']=[]
        for j,k in enumerate(root['keys'][1:]):
            rng=random.Random(k);wall=list(w.order)
            tail=wall[w.front:w.back+1];rng.shuffle(tail)
            for seat,p in enumerate(h.players):
                if seat==root['seat']:continue
                free=sorted(set(p.concealed)-set(p.revealed_retained))
                for card in rng.sample(free,min(3,len(free))):
                    a=wall.index(card)
                    assert not w.front<=a<=w.back
                    b=rng.randrange(len(tail))
                    wall[a],tail[b]=tail[b],wall[a]
            wall[w.front:w.back+1]=tail
            idx=i*3+j
            sess=alt.sessions[idx]
            sess.current_hand=MahjongHand(h.hand_id,h.dealer,tuple(wall))
            sess.events[0]['wall']=wall
            prefixes.append(acts)
    bad=set()
    for step in range(max(map(len,prefixes))+1):
        for i,acts in enumerate(prefixes):
            if step>=len(acts):alt.active[i]=False
        if alt.all_inactive():break
        picks={}
        for q,l in infer12(alt,mem):
            i=q.env_index;v=q.view;act=prefixes[i][step]
            if act not in v.actions:
                alt.active[i]=False;bad.add(i);continue
            picks[i]=v.actions.index(act)
            if act.player!=group[i//3][0]['seat'] and len(v.actions)>1:
                a=v.actions[int(l.argmax())]
                match[i]+=int((a.kind,[x//4 for x in a.tiles])==(act.kind,[x//4 for x in act.tiles]))
                count[i]+=1
        if picks:
            for end in alt.step(picks,drain=True):bad.add(end.env_index)
    for i,(root,s,prev,chain) in enumerate(group):
        w=s.current_hand.wall
        for j,k in enumerate(root['keys']):
            ix=i*3+j-1
            ok=j>0 and ix not in bad
            if ok:
                other=alt.sessions[ix]
                from pdh_v2.observation import acting_player
                ok=acting_player(other)==root['seat'] and torch.allclose(mem[ix,root["seat"]],prev[root["seat"]],atol=1e-5)
            if ok:
                src=other;hidden=mem[ix];links=alt._supply_chains[ix];wall=src.current_hand.wall.order
            else:
                src=s;hidden=prev;links=chain;wall=permute(w.order,w.front,w.back,k) if j else w.order
            root['changed'].append(bool(ok))
            root['agreement'].append([match[ix],count[ix]] if ok else None)
            allkeys.add(wall_fingerprint(wall))
            for a in range(2):
                ii=i*8+j*2+a
                session=copy.deepcopy(src)
                session.current_hand.wall.order=wall;session.events[0]['wall']=list(wall)
                if j:
                    session.seed=k;session.wall_rng=random.Random(k);session.horse_rng=random.Random(k^0x5A17A11)
                table.sessions[ii]=session;table._supply_chains[ii]=copy.deepcopy(links);states[ii]=hidden
    batch=group
    if True:
        ends={}
        for step in range(2048):
            assert not (D/'STOP').exists()
            picks={}
            for q,l in infer12(table,states):
                i=q.env_index;v=q.view
                picks[i]=int(l.argmax())
                if step==0:
                    root=batch[i//8][0]
                    assert v.player==root['seat'] and np.array_equal(v.observation,root['obs'])
                    assert np.array_equal([v.action_features[k] for k in root['indices']],root['actions'])
                    assert choices(v,l,0)[:2]==root['indices']
                    picks[i]=root['indices'][i%2]
            for h in table.step(picks,drain=True):ends[h.env_index]=h
            if table.all_inactive():break
        assert len(ends)==128
        ReplayWriter(folder/'hands.jsonl.gz').write_many(tuple(ends[i] for i in range(128)),update=shard)
    assert len(allkeys)==64
    atomic_json(folder/'nodes.json',dict(roots=[a[0] for a in group]))
    proof=dict(shard=shard,sha=digest(folder/'hands.jsonl.gz'),nodes=digest(folder/'nodes.json'),keys=sorted(allkeys))
    atomic_json(folder/'proof.json',proof)
    print(shard,flush=True)
    return proof
def main():
    D.mkdir();(D/'test').mkdir()
    with sqlite3.connect((here/'fresh11/registry.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
        seen={r[0] for r in db.execute('select fingerprint from walls')}
    for name in ['branch12','branch13','branch14','branch15','confirm15','branch16','extra16','branch17']:
        seen.update(read_json(here/name/'audit.json')['exposures'])
    atomic_json(D/'plan.json',dict(code=digest(Path(__file__)),literature=digest(here/'literature18.md'),base=digest(basefile),history=len(seen)))
    with ProcessPoolExecutor(6,initializer=init8,mp_context=multiprocessing.get_context('spawn')) as pool:
        proofs=list(pool.map(worker,range(40)))
    for proof in proofs:
        assert not seen.intersection(proof['keys'])
        seen.update(proof['keys'])
    atomic_json(D/'complete.json',dict(shards=proofs))
if __name__=='__main__':main()
