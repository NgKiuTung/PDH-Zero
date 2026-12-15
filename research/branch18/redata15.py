from model11 import *
from repeat15 import D,O,hidden,POS,wall_fingerprint
from pdh_v2.replay import HandTranscript,replay_hand
import gzip
seeds=[12007,12011,12037]
def data(split):
    if split=='test':assert (here/'branch15/lock.json').exists()
    plan=read_json(D/'plan.json')
    assert plan['code']==digest(here/'repeat15.py')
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
