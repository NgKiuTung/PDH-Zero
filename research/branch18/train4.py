from fresh4 import *
from learn3 import ledger
from pdh_v2.training.wall_registry import wall_fingerprint
import json,gzip,hashlib
import torch as t
from torch import nn
from torch.nn import functional as fn
G=F/'models'
def data(fresh):
    d=F if fresh else D
    hashes=read_json(d/('verified.json' if fresh else 'collection.json'))['shards']
    walls=set();rows=[]
    for i,a in enumerate(hashes):
        p=d/f'shard-{i}'/'parents.jsonl'
        g=p.with_name('hands.jsonl.gz')
        assert digest(p)==a['sha' if fresh else 'sha256'] and digest(g)==a['replays' if fresh else 'hands']
        with p.open() as s,gzip.open(g) as fp:
            for line in s:
                rec=json.loads(line)
                h=[json.loads(next(fp)) for _ in rec['digests']]
                assert [v['transcript']['state_sha256'] for v in h]==rec['digests']
                wall=wall_fingerprint(h[0]['transcript']['wall'])
                assert wall not in walls
                walls.add(wall)
                if not fresh and (not rec['node'] or derived_seed(rec['seed'],'branch-valid')%5==0):continue
                n=rec['node'];seat=rec['seat']
                targets=[]
                for j,v in enumerate(h):
                    out=ledger(v,seat)
                    chain=[e for e in v['audit']['supply_chain'] if e['external_supply'] and e['provider']==seat]
                    fed=any(e['claimant'] in v['winners'] for e in chain)
                    now=[]
                    if n:
                        assert out[:3]==n['labels'][j]
                        card=v['transcript']['actions'][n['step']]['tiles'][0]
                        now=[e for e in chain if e['supplied_tile']==card]
                        assert len(now)<=1
                    seatwise=[int(any(e['claimant']==(seat+k)%4 for e in now)) for k in range(1,4)]
                    winfeed=int(any(e['claimant'] in v['winners'] for e in now))
                    targets.append(out+[len(now),winfeed,int(fed),out[2]*int(fed),len(chain),int(bool(now) and now[0]['kind']=='OPEN_KONG')]+seatwise)
                rows.append((n,targets,rec['seed'],seat,rec['phase']))
            assert not fp.read(1)
    return rows,walls

def features(x):
    return t.cat([x[...,1052:1092],x[...,555:556],x[...,1092:1125]],-1)
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.body=nn.Sequential(nn.Linear(74,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU())
        self.feed=nn.Linear(32,3)
        self.events=nn.Linear(35,3)
        self.values=nn.Linear(35,3)
        nn.init.constant_(self.feed.bias,-3.)
        nn.init.constant_(self.events.bias,-2.)
        nn.init.constant_(self.values.bias,-2.)
    def forward(self,x):
        h=self.body(x)
        f=self.feed(h)
        joint=t.cat((h,f.sigmoid()),-1)
        return f,self.events(joint),fn.softplus(self.values(joint))

def check():
    free,total=t.cuda.mem_get_info()
    with (G/'gpu.log').open('a') as fp:print(time.time(),free,t.cuda.max_memory_reserved(),file=fp)
    assert free>6144*2**20 and not (F/'STOP').exists()
def main():
    assert r.identity(P)==read_json(F/'plan.json')['identity']
    G.mkdir()
    atomic_json(G/'protocol.json',dict(code=digest(Path(__file__)),steps=400,batch=256,lr=.0003,
        balanced='predicted income minus principal minus ordinary share minus 1 point per expected immediate feed. switch only if predicted income falls by <=0.25, win probability falls <=0.01 and principal rises <=0.10',
        auxiliary='seatwise immediate supply, win, direct hand, fed eventual winner with fork tile. equal weight parents',limit_mib=4096))
    rows,walls=data(False)
    assert len(rows)==3126
    atomic_json(G/'train_walls.json',dict(walls=sorted(walls)))
    dev=t.device('cuda:0')
    free,total=t.cuda.mem_get_info()
    assert free>11*2**30
    t.cuda.set_per_process_memory_fraction(4096*2**20/total)
    check()
    _,_,ctx=r.inputs(P,dev)
    x,_,mask=encode([v[0] for v in rows],ctx,dev)
    labels=t.nn.utils.rnn.pad_sequence([t.tensor(v[1],dtype=t.float32) for v in rows],batch_first=True).to(dev)
    raw=features(x)
    mu=raw[mask].mean(0);sd=raw[mask].std(0).clamp_min(.001)
    z=((raw-mu)/sd).clamp(-5,5)
    print('train',len(rows),int(mask.sum()),labels[mask].sum(0).tolist(),flush=True)
    for seed in read_json(F/'plan.json')['seeds']:
        t.manual_seed(seed)
        gen=t.Generator(device=dev).manual_seed(seed)
        net=Model().to(dev)
        opt=t.optim.AdamW(net.parameters(),lr=.0003)
        for step in range(400):
            if step%40==0:check()
            idx=t.randint(len(rows),(256,),generator=gen,device=dev)
            f,b,p=net(z[idx]);lab=labels[idx];valid=mask[idx]
            ev=fn.binary_cross_entropy_with_logits(b,lab[:,:,[7,5,9]],reduction='none').mean(-1)
            feed=fn.binary_cross_entropy_with_logits(f,lab[:,:,14:17],reduction='none').mean(-1)
            err=p-lab[:,:,[0,3,2]]/16.
            aux=ev+feed+err.square().mean(-1)
            pair=(err[:,:,None]-err[:,None,:]).square().mean(-1)
            m=(valid[:,:,None]&valid[:,None,:]).triu(1)
            loss=((aux*valid).sum(1)/valid.sum(1)+(pair*m).sum((1,2))/m.sum((1,2))).mean()
            opt.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
        t.save(dict(state=net.cpu().state_dict(),mu=mu.cpu(),sd=sd.cpu()),G/f'{seed}.pt')
        print(seed,loss.item(),flush=True)
    check()
    atomic_json(G/'done.json',{f.name:digest(f) for f in G.glob('*.pt')})
if __name__=='__main__':main()
