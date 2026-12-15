import numpy as np,json,hashlib,csv
from pathlib import Path
D=Path(__file__).resolve().parent/'branch10'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
plan=json.loads((D/'supplement.json').read_text())
assert sha(D/'expand.json')==plan['weights'] and sha(Path(__file__))==plan['code']
z=np.load(D/'paired.npz');ix=z['ix'];y=z['y']
w=json.loads((D/'expand.json').read_text())['w']
base=z['branch8']
extra=z['pool']&(z['features']@np.array(w[:6])>w[7])
arms=dict(bo=z['bo'],expand=base|extra,only_add=base|z['bo'],only_remove=base&z['bo'])
def result(mask):
    a=y[:,0].copy();a[ix[mask]]=y[ix[mask],1];return a
ref=result(base);out={}
for name,m in arms.items():
    v=result(m);d=v-ref
    r=dict(n=int(m.sum()),changes=int((m!=base).sum()),vs8=d.sum(0).tolist(),vsRC=(v-y[:,0]).sum(0).tolist())
    for i,label in [(7,'win'),(22,'high'),(8,'feed'),(9,'fed_winner'),(17,'potential_up')]:
        r[label]=dict(lost=np.flatnonzero(d[:,i]<0).tolist(),added=np.flatnonzero(d[:,i]>0).tolist())
    out[name]=r
    print(name,r['changes'],r['vs8'],r['high'])
assert out['bo']['vs8']==json.loads((D/'report.json').read_text())['contrasts']['branch8']['delta']
assert np.array_equal(np.add(out['only_remove']['vs8'],out['only_add']['vs8']),out['bo']['vs8'])
(D/'contrasts.json').write_text(json.dumps(out,indent=2))
with (D/'nodes.csv').open(encoding='utf-8-sig') as f,(D/'changes.csv').open('w',newline='',encoding='utf-8-sig') as g:
    rows=csv.DictReader(f)
    writer=csv.DictWriter(g,fieldnames=['operation']+rows.fieldnames)
    writer.writeheader()
    for row in rows:
        if row['branch8']!=row['bo']:
            writer.writerow(dict(operation='add' if row['bo']=='1' else 'remove',**row))
