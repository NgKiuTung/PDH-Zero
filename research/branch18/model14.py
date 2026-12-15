from model11 import *
from generate14 import D,O,hidden,POS,wall_fingerprint
from pdh_v2.replay import HandTranscript,replay_hand
import gzip
seeds=[12007,12011,12037]
def data(split):
    if split=='test':assert (D/'lock.json').exists()
    plan=read_json(D/'plan.json')
    assert plan['code']==digest(here/'generate14.py')
    folder=D/split
    nodes=read_json(folder/'nodes.json')['roots']
    y=[];walls=set()
    size=16
    for i in range(len(nodes)//size):
        shard=i
        path=folder/f'{shard}.jsonl.gz'
        assert digest(path)==read_json(path.with_suffix('.json'))['sha']
        with gzip.open(path) as stream:
            for n in nodes[size*i:size*i+size]:
                group=[]
                for key in n['keys']:
                    wall=hidden(n['cards'],key)
                    fp=wall_fingerprint(wall)
                    assert fp in plan['walls'] and fp not in walls and sorted(wall)==list(range(136))
                    walls.add(fp);pair=[]
                    for j in range(2):
                        h=json.loads(next(stream));t=h['transcript'];a=t['actions'][0]
                        assert h['audit']['session_seed']==key and tuple(t['wall'])==wall
                        assert a['kind']=='DISCARD' and a['player']==0 and a['tiles'][0]//4==np.argmax(n['actions'][j][7:41])
                        assert sum(h['receipt'])==0
                        if len(group)==0 and n['id']%16==0:
                            replay_hand(HandTranscript.from_json(json.dumps(t).encode()))
                        row=measure(h,0,n)+train7.income(h,0)
                        assert row[0]==sum(row[20:22]) and row[6]==h['receipt'][0]
                        pair.append(row)
                    group.append(pair)
                y.append(group)
                n['labels']=[[0]*3,[0]*3]
            assert not stream.read()
    y=np.array(y)
    assert y.shape==(len(nodes),2 if split=='train' else 4,2,23)
    return nodes,y
def features12(nodes,ctx):
    # Frozen route features + discard type. Never use hidden cards, outcomes, ids or seeds.
    safe=[{k:n[k] for k in ['obs','actions','history','supply','labels','left']} for n in nodes]
    return torch.cat([project10(safe,ctx),torch.tensor([[a[7:41] for a in n['actions']] for n in safe],device=device,dtype=torch.float32)],2)
def network():
    return nn.Sequential(nn.Linear(125,48),nn.SiLU(),nn.Linear(48,6)).to(device)
def assign(pilot):
    rng=np.random.default_rng(14023)
    scores=np.abs(pilot)
    rank=np.stack([scores[:,0]+2*scores[:,2],scores[:,1],scores[:,4]+3*scores[:,5]])
    orders=[np.lexsort((rng.random(512),-s)) for s in rank]
    chosen={}
    for step in range(256):
        j=step%3
        i=next(int(k) for k in orders[j] if k not in chosen)
        chosen[i]=[j,float(rank[j,i])]
    return chosen
def fit():
    setup8()
    assert not (D/'lock.json').exists()
    import model12
    a,y=model12.data('train');b,t=model12.data('test')
    nodes=a+b
    assert len({tuple(sorted(c//4 for c in n['cards'])) for n in nodes})==512
    _,_,ctx=inputs(None,device)
    x=features12(nodes,ctx)
    wide=np.concatenate([y[:,:4],t])
    def delta(v):return (v[:,:,1]-v[:,:,0])[:,:,[20,3,22,7,8,9]]/[12,8,1,1,1,1]
    d=delta(wide)
    chosen=assign(d[:,0]);rand=np.random.default_rng(14027).permutation(512)[:256]
    def target(ids):
        r=d[:,1].copy()
        r[ids]=d[ids,1:4].mean(1)
        return r
    follow=(d[:,1:]!=0).any(1)
    atomic_json(D/'allocation.json',dict(chosen={str(k):v for k,v in chosen.items()},random=rand.tolist(),
        selected=follow[list(chosen)].sum(0).tolist(),others=follow[[i for i in range(512) if i not in chosen]].sum(0).tolist()))
    proofs={}
    for name,avg in [('deep',delta(y).mean(1)),('wide',d[:,:3].mean(1)),('random',target(rand)),('stratified',target(list(chosen)))]:
        raw=x[:len(avg)]
        mu=raw.mean((0,1));sd=raw.std((0,1)).clamp_min(.001)
        z=((raw-mu)/sd).clamp(-4,4)
        target_tensor=torch.tensor(avg,device=device,dtype=torch.float32)
        for seed in seeds:
            torch.manual_seed(seed)
            net=network()
            opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.1)
            for j in range(120):
                if j%30==0:guard()
                a=net(z)
                loss=fn.mse_loss(a[:,1]-a[:,0],target_tensor)
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            f=D/f'{name}{seed}.pt'
            torch.save(dict(state=net.cpu().state_dict(),mu=mu.cpu(),sd=sd.cpu()),f)
            proofs[f.name]=dict(sha=digest(f),loss=loss.item())
        print(name,loss.item(),flush=True)

    atomic_json(D/'lock.json',dict(code=digest(Path(__file__)),validation=digest(here/'validate14.py'),weights=proofs,gpu=torch.cuda.get_device_name(),utility=[12,-8,6,2,-1,-6],primary='stratified vs random; wide vs deep; top 128 budget, diagnostic only',steps=120))
if __name__=='__main__':fit()
