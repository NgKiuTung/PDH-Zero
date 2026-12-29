"""Exploratory denominator check. Number of own discards actually reached."""
import numpy as np,json,gzip
from pathlib import Path
for name in ['branch21','confirm21']:
    d=Path(__file__).resolve().parent/name
    y=np.load(d/'y.npy')
    z=np.load(d/'decision.npz')
    a=y.shape[2]//2
    count=np.zeros((2048,3,2),int)
    for j in range(128):
        f=d/'test'/str(j)
        with gzip.open(f/'hands.jsonl.gz') as g:
            for n in json.loads((f/'nodes.json').read_bytes())['roots']:
                for w in range(3):
                    for k in range(2*a):
                        line=next(g)
                        if k%a:continue
                        acts=json.loads(line)['transcript']['actions'][n['step']:]
                        count[n['id'],w,k//a]=sum(t['kind']=='DISCARD' and t['player']==n['seat'] for t in acts)
    out={}
    for policy in ['base','b20','b21']:
        m=z[policy] if policy!='base' else np.zeros(2048,bool)
        turns=np.where(m[:,None],count[:,:,1],count[:,:,0])
        payments=np.where(m[:,None,None],y[:,:,a,23:29],y[:,:,0,23:29])
        n=np.array([(turns>j).sum() for j in range(5)]+[np.maximum(0,turns-5).sum()])
        out[policy]=dict(discards=n.tolist(),principal=payments.sum((0,1)).tolist(),per100=(100*payments.sum((0,1))/n).tolist())
    (d/'exposure.json').write_text(json.dumps(out,indent=2))
    print(name,out['base'])
