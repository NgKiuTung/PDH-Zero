import json,numpy as np,csv,gzip,hashlib
from pathlib import Path
p=Path(__file__).resolve().parent
z=np.load(p/'branch8/paired.npz')
ix=z['ix'];y=z['y'];pred=z['p']
rows=[]
for f in sorted((p/'fresh/validation').glob('shard-*/parents.jsonl')):
    meta=json.loads(f.with_name('verified.json').read_text())
    assert hashlib.sha256(f.read_bytes()).hexdigest()==meta['sha']
    assert hashlib.sha256(f.with_name('hands.jsonl.gz').read_bytes()).hexdigest()==meta['replays']
    with gzip.open(f.with_name('hands.jsonl.gz')) as g:
        for l in f.open():
            row=json.loads(l)
            i=row['id'];n=row['node']
            for j,d in enumerate(row['digests']):
                h=json.loads(next(g))
                assert h['receipt'][row['seat']]==y[i,j,6] and h['transcript']['state_sha256']==d
            if not n:continue
            k=len(rows)
            assert ix[k]==i
            cards=[int(np.argmax(a[7:41])) for a in n['actions']]
            rows.append(dict(id=i,seed=row['seed'],phase=row['phase'],seat=row['seat'],step=n['step'],gap=n['gap'],first=cards[0],second=cards[1],
                predicted_loss=pred[k,0,10],predicted_gain=pred[k,1,10],opportunity=pred[k,0,16],gain=pred[k,1,16],
                **{name:int(z[name][k]) for name in ['bo','branch7','standalone','no_feed','swap']},
                **{name+str(j):y[i,j,s] for j in (0,1) for name,s in dict(base=20,income=0,direct=1,share=2,score=6,feed=8,linked=9).items()}))
def save(name,items):
    with (p/'branch8'/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(items)
save('nodes.csv',rows)
save('high.csv',[row for row in rows if row['bo'] and (row['base0']>=12)!=(row['base1']>=12)])
for row in rows:
    if row['bo'] and row['base0']>=12 and row['base1']<12:print(row['id'],row['phase'],row['base0'],row['base1'],row['direct1'],row['score0'],row['score1'],round(row['predicted_loss'],4))
print('checked',len(rows))
for k in ['bo','branch7','standalone']:
    a=y[:,0];v=a.copy();v[ix[z[k]]]=y[ix[z[k]],1]
    print(k,[(int(m.sum()),(v-a)[m].sum(0)[[20,0,1,2,6]].tolist()) for m in [(a[:,7]>0)&(v[:,7]==0),(a[:,7]==0)&(v[:,7]>0),(a[:,7]>0)&(v[:,7]>0)]])
