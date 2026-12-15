from fresh7 import *
H=R/'fresh'
import fit6 as old
from audit6 import measure,ledger,SimpleNamespace,payment_attribution,COLS
from torch import nn
from torch.nn import functional as fn
import fit6
T=H/'trained'
device=torch.device('cuda')
seeds7=(7351,7357,7369)
def guard7():
    free,total=torch.cuda.mem_get_info()
    assert free>6*2**30 and not (H/'STOP').exists()
    with (H/'memory.log').open('a') as f:print(time.time(),free,torch.cuda.max_memory_reserved(),file=f)
def initgpu():
    old.prepare_gpu()
    old.guard=guard7
    guard7()
def income(h,seat):
    paid=payment_attribution(SimpleNamespace(**h),seat)['payments']
    inc=[x for x in paid if x['winner']==seat]
    earned=sum(x['before_horses'] for x in inc)
    horse=sum(x['horse_uplift'] for x in inc)
    assert earned+horse==max(0,h['receipt'][seat])
    return [earned,horse,int(earned>=12)]
def dataset(split):
    fresh=split=='validation'
    root=H if fresh else B
    if fresh:assert (R/'branch8/lock.json').exists()
    info=read_json(root/'complete.json')
    if not fresh:nodes0,ix0,y0=old.load_split(split)
    nodes=[];ix=[];values=[];walls=set()
    for proof in sorted((p for p in info['shards'] if p['split']==split),key=lambda p:p['shard']):
        folder=root/split/('shard-%03d'%proof['shard'])
        path=folder/'parents.jsonl';replay=folder/'hands.jsonl.gz'
        assert digest(path)==proof['sha'] and digest(replay)==proof['replays']
        with gzip.open(replay) as g,path.open() as f:
            for l in f:
                row=json.loads(l);i=len(values);seat=row['seat'];node=row['node']
                assert row['id']==i
                if fresh:assert row['seed']==derived_seed(i,'branch8-local-opportunity')
                if node:nodes.append(node);ix.append(i)
                outcomes=[]
                for j,key in enumerate(row['digests']):
                    h=json.loads(next(g));tr=h['transcript']
                    assert tr['state_sha256']==key and h['audit']['session_seed']==row['seed']
                    if not j:
                        wall=tr['wall']
                        fp=wall_fingerprint(wall)
                        assert fp not in walls
                        walls.add(fp)
                        if fresh:
                            ordered=list(range(136));random.Random(row['seed']).shuffle(ordered)
                            assert ordered==wall
                    else:assert tr['wall']==wall
                    base=measure(h,seat,node) if fresh else y0[i,j].tolist()
                    add=income(h,seat) if base[7] else [0]*3
                    assert sum(add[:2])==base[0]
                    outcomes.append(base+add)
                values.append([outcomes[0],outcomes[-1]])
            assert not g.read()
    assert len(values)==sizes[split]
    return nodes,np.array(ix),np.array(values)
