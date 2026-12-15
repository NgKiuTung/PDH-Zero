from model11 import *
from generate13 import D,O,allocation,hidden,POS,wall_fingerprint
from pdh_v2.replay import HandTranscript,replay_hand
import gzip
seeds=[12007,12011,12037]
def data(split):
    if split=='test':assert (D/'lock.json').exists()
    plan=read_json(D/'plan.json')
    assert plan['code']==digest(here/'generate13.py')
    folder=D/split
    nodes=read_json(folder/'nodes.json')['roots']
    y=[];walls=set()
    size=16 if split=="train" else 12
    for i in range(len(nodes)//size):
        shard=i+(8 if split=='test' else 0)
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
def fit():
    setup8()
    assert not (D/'lock.json').exists()
    extra,more=data('train')
    import model12
    nodes,y=model12.data('train')
    assert np.array_equal(y,np.load(O/'train.npy'))
    sel=allocation(y)
    assert all(nodes[i]['cards']==r['cards'] and i==r['id'] for i,r in zip(sel,extra,strict=True))
    _,_,ctx=inputs(None,device)
    x=features12(nodes,ctx)
    mu=x.mean((0,1));sd=x.std((0,1)).clamp_min(.001)
    z=((x-mu)/sd).clamp(-4,4)
    d=(y[:,:,1]-y[:,:,0])[:,:,[20,3,22,7,8,9]]/[12,8,1,1,1,1]
    proofs={}
    new=(more[:,:,1]-more[:,:,0])[:,:,[20,3,22,7,8,9]]/[12,8,1,1,1,1]
    seq=d[:,2:4].mean(1)
    seq[sel]=np.concatenate([d[sel,2:],new],axis=1).mean(1)
    assert 128*2+128*6==256*4
    for name,avg in [('uniform',d[:,2:].mean(1)),('adaptive',seq),('all6',d.mean(1))]:
        target=torch.tensor(avg,device=device,dtype=torch.float32)
        for seed in seeds:
            torch.manual_seed(seed)
            net=network()
            opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.1)
            for j in range(120):
                if j%30==0:guard()
                a=net(z)
                loss=fn.mse_loss(a[:,1]-a[:,0],target)
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            f=D/f'{name}{seed}.pt'
            torch.save(dict(state=net.cpu().state_dict(),mu=mu.cpu(),sd=sd.cpu()),f)
            proofs[f.name]=dict(sha=digest(f),loss=loss.item())
        print(name,loss.item(),flush=True)
    np.save(D/'extra.npy',more)
    atomic_json(D/'lock.json',dict(code=digest(Path(__file__)),validation=digest(here/'validate13.py'),weights=proofs,gpu=torch.cuda.get_device_name(),utility=[12,-8,6,2,-1,-6],primary='adaptive vs uniform, identical top 96 budget, diagnostic only',steps=120))
if __name__=='__main__':fit()
