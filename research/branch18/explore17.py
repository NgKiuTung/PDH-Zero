from model17 import *
import copy,gzip,csv
from pdh_v2.game.engine import MahjongHand
from pdh_v2.replay.transcript import _action_from_data
from pdh_v2.table.labels import waiting_capabilities
z=np.load(D/'results.npz')
y=z['y'].astype(float)
d=y[:,:,1]-y[:,:,0]
rows=[]
for j in range(24):
    f=D/'test'/str(j)
    with gzip.open(f/'hands.jsonl.gz') as g:
        for n in read_json(f/'nodes.json')['roots']:
            assert n['id']==len(rows)
            ts=[json.loads(next(g))['transcript'] for _ in range(2)]
            for _ in range(14):next(g)
            t=ts[0];s=n['seat'];r=n['step']
            h=MahjongHand(t['hand_id'],t['dealer'],tuple(t['wall']))
            for a in t['actions'][:r]:h.step(_action_from_data(a))
            seen=set(h.players[s].concealed)
            for p in h.players:
                seen.update(p.discards);seen.update(p.revealed_retained)
                for rec in p.melds:seen.update(rec.meld.tiles)
            left=4-np.bincount([v//4 for v in seen],minlength=34)
            waits=[];pairs=[]
            for t in ts:
                p=copy.deepcopy(h.players[s])
                c=t['actions'][r]['tiles'][0]
                pairs.append(int(sum(x//4==c//4 for x in p.concealed)>=2))
                p.concealed.remove(c)
                w,_,_,_,_,valid=waiting_capabilities(p,h.wall.remaining,h.pass_win_locked[s])
                assert valid
                waits.append(int(w@left))
            rows.append([*waits,*pairs])
with (D/'visible.csv').open('w',newline='') as f:
    wr=csv.writer(f);wr.writerow(['id','wait0','wait1','duplicate0','duplicate1'])
    for i,row in enumerate(rows):wr.writerow([i,*row])
a,b,c,e=np.array(rows).T
base=z['pc_cal_positive_mask']
out=dict(any_wait=int(((a+b)>0).sum()),diff=int((a!=b).sum()),reduced=int((b<a).sum()))
for k,m in [('wait',b>=a),('duplicate',e<=c),('both',(b>=a)&(e<=c))]:
    g=d[base&m]
    out[k]=dict(n=len(g),lost=int((g[:,:,22]<0).sum()),added=int((g[:,:,22]>0).sum()),delta=g.sum((0,1)).tolist())
u=d[:,:,20]-d[:,:,3]+6*d[:,:,22]+2*d[:,:,7]
v=u[:,:4].sum(1)*u[:,4:].sum(1)
out['no_supply_split']=[int((v>0).sum()),int((v<0).sum()),int((v==0).sum())]
out['supply_counts']={str(i):int(((d[:,0,8]==i)&base).sum()) for i in [-1,0,1]}
out['both_feed']=int(((y[:,0,0,8]>0)&(y[:,0,1,8]>0)&base).sum())
print(out)
(D/'explore.json').write_text(json.dumps(out,indent=2))
