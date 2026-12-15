import csv,gzip,json,hashlib,numpy as np
from pathlib import Path
P=Path(__file__).resolve().parent
D=P/'branch11'
Z=np.load(D/'paired.npz')
report=json.loads((D/'report.json').read_text())
ix=Z['ix'];y=Z['y'];rows=[];count=0;walls=set()
assert np.array_equal(y[:,:,6],y[:,:,0]-y[:,:,1]-y[:,:,2])
assert np.array_equal(y[:,:,1],y[:,:,3]+y[:,:,4])
assert np.array_equal(y[:,:,0],y[:,:,20]+y[:,:,21])
for file in sorted((P/'fresh11/validation').glob('shard-*/parents.jsonl')):
    meta=json.loads(file.with_name('verified.json').read_text())
    gz=file.with_name('hands.jsonl.gz')
    for f,key in [(file,'sha'),(gz,'replays')]:
        assert hashlib.sha256(f.read_bytes()).hexdigest()==meta[key]
    with gzip.open(gz) as g:
        for line in file.open():
            v=json.loads(line);i=v['id'];n=v['node'];seat=v['seat']
            assert i==count and len(v['digests'])==1+int(bool(n))
            count+=1
            hands=[]
            for j,d in enumerate(v['digests']):
                h=json.loads(next(g));tr=h['transcript'];wall=tr['wall']
                assert sorted(wall)==list(range(136)) and tr['state_sha256']==d
                assert h['receipt'][seat]==y[i,j,6] and sum(h['receipt'])==0
                if j:assert hands[0]['transcript']['wall']==wall
                else:walls.add(bytes(x//4 for x in wall))
                hands.append(h)
            if not n:continue
            k=len(rows);assert ix[k]==i
            s=n['step'];acts=[h['transcript']['actions'] for h in hands]
            assert acts[0][:s]==acts[1][:s]
            row=dict(id=i,seat=seat,phase=v['phase'],left=n['left'],step=s,gap=n['gap'],lost_prob=Z['p'][k,0,1],gain_prob=Z['p'][k,1,1],
                     **{m:int(Z[m][k]) for m in report['results']})
            for j,h in enumerate(hands):
                act=acts[j][s]
                assert act['kind']=='DISCARD' and act['player']==seat
                tile=act['tiles'][0]
                fed=[e for e in h['audit']['supply_chain'] if e['external_supply'] and e['provider']==seat and e['supplied_tile']==tile]
                assert len(fed)==y[i,j,8] and int(any(e['claimant'] in h['winners'] for e in fed))==y[i,j,9]
                row['tile'+str(j)]=tile//4
                row['claim'+str(j)]=fed[0]['kind'] if fed else ''
                row['method'+str(j)]=h['method']
                row.update({key+str(j):y[i,j,l] for l,key in enumerate(report['columns'])})
            assert row['tile0']!=row['tile1']
            rows.append(row)
        assert not g.read()
assert count==len(walls)==8192 and len(ix)==len(rows)
for name,info in report['results'].items():
    ids=ix[Z[name]]
    assert (y[ids,1]-y[ids,0]).sum(0).tolist()==info['delta']
for name,group in [('nodes',rows),('high',[r for r in rows if r['bo'] and r['high0']!=r['high1']]),('supply',[r for r in rows if r['bo'] and (r['feed0'] or r['feed1'])])]:
    with (D/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(group)
    print(name,len(group))
print('PASS',count,len(ix),count+len(ix))
