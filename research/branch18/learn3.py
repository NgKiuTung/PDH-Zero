import torch as t, json,gzip,time,os
from torch import nn
from torch.nn import functional as fn
from fresh3 import F,R,D,r,P,digest,atomic_json,read_json,encode
from pdh_v2.branch.model import net_score
from types import SimpleNamespace
from pdh_v2.training.loss_attribution import payment_attribution
from pdh_v2.training.responsibility_metrics import responsibility_row
from pdh_v2.training.wall_registry import wall_fingerprint
from pdh_v2.table.study_contract import derived_seed
G=F/'gpu-v2'
dev=t.device('cuda:0')
def check():
    free,total=t.cuda.mem_get_info()
    assert free>6144*2**20 and not (F/'STOP').exists()
    with (G/'usage.log').open('a') as f:print(time.time(),free,t.cuda.max_memory_reserved(),file=f)
def ledger(rec,seat):
    details=payment_attribution(SimpleNamespace(**rec),seat)
    row=dict(candidate_seat=seat,score=rec['receipt'][seat],**details)
    a=responsibility_row(row)
    return [a[k] for k in ('total_income','direct_loss','ordinary_self_draw_share','direct_principal','direct_horse_uplift','direct_loss_hand')]+[row['score'],int(seat in rec['winners'])]
def load(fresh):
    rows=[]; allhands=[]; seen=set()
    folder=F if fresh else D
    hashes=read_json(folder/('verified.json' if fresh else 'collection.json'))['shards']
    for k,info in enumerate(hashes):
        path=folder/f'shard-{k}'/'parents.jsonl'
        rp=path.with_name('hands.jsonl.gz')
        assert digest(path)==info['sha' if fresh else 'sha256'] and digest(rp)==info['replays' if fresh else 'hands']
        with gzip.open(rp) as fp,path.open() as stream:
            for line in stream:
                item=json.loads(line)
                recs=[json.loads(next(fp)) for _ in item['digests']]
                assert [h['transcript']['state_sha256'] for h in recs]==item['digests']
                wall=wall_fingerprint(recs[0]['transcript']['wall'])
                assert wall not in seen
                seen.add(wall)
                if not fresh and derived_seed(item['seed'],'branch-valid')%5==0:continue
                n=item['node']
                seat=item['seat']
                if fresh:allhands.append(ledger(recs[0],seat))
                if n:
                    labels=[]
                    for rec in recs[:2]:
                        acts=rec['transcript']['actions'][n['step']+1:n['step']+4]
                        assert [a['player'] for a in acts]==[(seat+j)%4 for j in (1,2,3)]
                        labels.append([int(a['kind']!='PASS') for a in acts])
                    rows.append((n,labels))
            assert not fp.read(1)
    return rows,seen
def inputs(x,arm):
    a=x[:,:,1052:1080]
    u=x[:,:,1080:1092]
    risk=x[:,:,1119:1125].reshape(len(x),2,3,2)
    route=x[:,:,1092:1119].reshape(len(x),2,3,9)
    if arm=='own':risk=t.zeros_like(risk)
    if arm!='full':route=t.zeros_like(route)
    return t.cat([a,u,x[:,:,555:556],risk.flatten(2),route.flatten(2),
        (route[:,:,:,:8]*a[:,:,None,8:16]).flatten(2),
        (risk[:,:,:,0,None]*u.reshape(len(x),2,3,4)).flatten(2)],2)
class Net(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.shared=nn.Sequential(nn.Linear(d,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU())
        self.respond=nn.Linear(32,3)
        self.value=nn.Linear(35,3)
        nn.init.constant_(self.respond.bias,-3.)
        nn.init.constant_(self.value.bias,-2.)
    def forward(self,x):
        z=self.shared(x)
        logits=self.respond(z)
        parts=fn.softplus(self.value(t.cat([z,logits.sigmoid()],-1)))
        return parts,logits
def train():
    G.mkdir()
    assert r.identity(P)==read_json(F/'plan.json')['identity']
    assert t.cuda.mem_get_info()[0]>11*2**30
    t.cuda.set_per_process_memory_fraction(4096*2**20/t.cuda.mem_get_info()[1])
    check()
    cfg=read_json(F/'protocol.json')
    plan=read_json(F/'plan.json')
    atomic_json(G/'config.json',dict(code=digest(__file_path__),protocol=digest(F/'protocol.json'),pid=os.getpid(),gpu_name=t.cuda.get_device_name(),**cfg))
    rows,_=load(False)
    assert len(rows)==3126
    _,_,ctx=r.inputs(P,dev)
    x,y,m=encode([v[0] for v in rows],ctx,dev)
    x=x[:,:2]; y=y[:,:2]/32.
    resp=t.tensor([v[1] for v in rows],device=dev,dtype=t.float32)
    assert m[:,:2].all()
    for arm in plan['arms']:
        raw=inputs(x,arm)
        mean=raw.mean((0,1));std=raw.std((0,1)).clamp_min(.001)
        z=((raw-mean)/std).clamp(-6,6)
        for seed in plan['seeds']:
            t.manual_seed(seed)
            model=Net(z.size(-1)).to(dev)
            opt=t.optim.AdamW(model.parameters(),lr=cfg['lr'])
            gen=t.Generator(device=dev).manual_seed(seed)
            for j in range(cfg['steps']):
                if j%50==0:check()
                idx=t.randint(len(x),(cfg['batch'],),device=dev,generator=gen)
                p,b=model(z[idx])
                e=p-y[idx]
                loss=net_score(e).diff(dim=1).square().mean()+.25*e.square().mean()+.05*fn.binary_cross_entropy_with_logits(b,resp[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            file=G/f'{arm}-{seed}.pt'
            t.save(dict(weights=model.cpu().state_dict(),mean=mean.cpu(),std=std.cpu()),file)
            print(arm,seed,float(loss),flush=True)
    check()
    atomic_json(G/'done.json',{f.name:digest(f) for f in G.glob('*.pt')})
from pathlib import Path
__file_path__=Path(__file__)
if __name__=='__main__':train()
