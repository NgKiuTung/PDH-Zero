"""Offline integrity checks. Only Python, NumPy and the experiment files are needed."""
import numpy as np,hashlib,json,sqlite3
from pathlib import Path
P=Path(__file__).resolve().parent
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
db=sqlite3.connect((P/'fresh11/registry.sqlite3').as_uri()+'?mode=ro',uri=True)
seen={r[0] for r in db.execute('select fingerprint from walls')}
for name in ['branch12','branch13','branch14','branch15','confirm15','branch16','extra16','branch17','branch18','natural18','branch19']:
    seen.update(read(P/name/'audit.json')['exposures'])
for name in ['branch20','confirm20']:
    d=P/name
    main=name=='branch20'
    plan=read(d/'plan.json');lock=read(d/'lock.json');audit=read(d/'audit.json')
    assert plan['code']==sha(P/('generate20.py' if main else 'repeat20.py'))
    assert plan['protocol']==sha(P/('literature20.md' if main else 'confirm20.md'))
    assert plan['lock']==sha(P/'branch19/lock.json')
    assert lock['code']==sha(P/'model20.py')
    assert lock['analysis']==sha(P/('effect20.py' if main else 'recheck20.py'))
    assert lock['decision']==sha(d/'decision.npz')
    assert audit['sha']==sha(d/'y.npy') and audit['replayed']==8192
    if not main:assert lock['parent']==plan['frozen']==sha(P/'branch20/lock.json')
    for file,h in lock['weights'].items():assert sha(P/'branch20'/file)==h
    keys=set()
    for p in read(d/'complete.json')['shards']:
        f=d/'test'/str(p['shard'])
        assert sha(f/'hands.jsonl.gz')==p['sha'] and sha(f/'nodes.json')==p['nodes']
        keys.update(p['keys'])
    assert len(keys)==4096 and not keys.intersection(seen) and keys.issubset(audit['exposures'])
    seen.update(audit['exposures'])
    y=np.load(d/'y.npy')[:,0].astype(float)
    z=np.load(d/'decision.npz')
    assert y.shape==(4096,2,23)
    assert np.all(y[:,:,0]-y[:,:,1]-y[:,:,2]==y[:,:,6])
    assert np.all(y[:,:,1]==y[:,:,3]+y[:,:,4])
    assert np.all(y[:,:,22]==(y[:,:,20]>=12))
    assert np.array_equal(z['online'],z['pre']&(z['high'][:,0]<=lock['threshold']))
    for k,a in read(d/'effects.json')['policies'].items():
        m=z[k];delta=(y[m,1]-y[m,0]).sum(0)
        assert np.array_equal(delta,a['delta']) and a['n']==m.sum()
        assert a['saved']-a['incurred']==-delta[3] and a['added']-a['lost']==delta[22]
        assert a['created']-a['prevented']==delta[8]
        if k in ['main512','cost512','nohigh512','b19512']:assert m.sum()==512
    print(name,'PASS',len(keys),audit['replayed'])
