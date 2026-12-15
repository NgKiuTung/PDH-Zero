from pathlib import Path
import json,numpy as np,hashlib,csv
P=Path(__file__).resolve().parent
D=P/'branch11'
assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest()==json.loads((D/'supplement.json').read_text())['sha']
z=np.load(D/'paired.npz')
ix=z['ix'];y=z['y'];m=z['branch9'];e=z['features']
w=json.loads((D/'lock.json').read_text())['methods']['bo']['w']
score=e@np.array([1,*w[:3]])
assert np.array_equal(m&(score.mean(0)-w[3]*score.std(0)>w[4]),z['bo'])
# Veto only if all five models see a negative margin and average loss exceeds 0.05.
soft=m&~((score.max(0)<0)&(score.mean(0)<-.05))
def actual(mask):
    a=y[:,0].copy();ids=ix[mask];a[ids]=y[ids,1];return a
def compare(mask):
    a=actual(m);b=actual(mask);d=b-a
    r=dict(n=int(mask.sum()),removed=int((m&~mask).sum()),vs9=d.sum(0).tolist(),vsRC=(b-y[:,0]).sum(0).tolist())
    for j,k in [(7,'win'),(22,'high'),(8,'feed'),(9,'fed_winner'),(17,'route_up'),(3,'principal')]:
        r[k]=dict(decrease=np.flatnonzero(d[:,j]<0).tolist(),increase=np.flatnonzero(d[:,j]>0).tolist())
    return r
res={'bo':compare(z['bo']),'soft':compare(soft)}
for key,mask in [('all',np.ones(len(ix),bool)),('branch9',m),('kept',z['bo']),('removed',m&~z['bo'])]:
    rows={}
    for j,col in [(0,7),(1,22),(3,3),(5,8)]:
        truth=np.sign(y[ix,1,col]-y[ix,0,col])
        pred=np.sign(z['p'][:,1,j]-z['p'][:,0,j])
        s=mask&(truth!=0)
        rows[col]=dict(n=int(s.sum()),correct=int((truth[s]==pred[s]).sum()),positive=int((truth[s]>0).sum()))
    res[key+'_direction']=rows
(D/'audit.json').write_text(json.dumps(res,indent=2))
with (D/'nodes.csv').open(encoding='utf-8-sig') as f,(D/'veto.csv').open('w',newline='',encoding='utf-8-sig') as g:
    rows=csv.DictReader(f)
    out=csv.DictWriter(g,fieldnames=['soft_keep','margin','spread']+rows.fieldnames);out.writeheader()
    for k,row in enumerate(rows):
        assert int(row['id'])==ix[k]
        if m[k] and not z['bo'][k]:
            out.writerow(dict(soft_keep=int(soft[k]),margin=score[:,k].mean(),spread=score[:,k].std(),**row))
print(res)
