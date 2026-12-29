from pathlib import Path
import hashlib,json,sqlite3,numpy as np
P=Path(__file__).resolve().parent;D=P/'branch21'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
lock=read(D/'lock.json');plan=read(D/'plan.json')
assert sha(P/'generate21.py')==plan['code'] and sha(P/'literature21.md')==plan['protocol']
assert sha(P/'branch20/lock.json')==plan['lock']
assert all(sha(P/f)==v for f,v in lock['code'].items())
assert all(sha(D/f)==v for f,v in lock['weights'].items())
assert all(sha(D/(f+'.npy'))==v for f,v in lock['inputs'].items())
assert sha(D/'decision.npz')==lock['decision']
audit=read(D/'audit.json')
assert audit['auditor']==sha(P/'replay21.py')
assert audit['sha']==sha(D/'y.npy') and audit['replayed']==24576
with sqlite3.connect((P/'fresh11/registry.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
    seen={r[0] for r in db.execute('select fingerprint from walls')}
for name in ['branch12','branch13','branch14','branch15','confirm15','branch16','extra16','branch17','branch18','natural18','branch19','branch20','confirm20']:
    seen.update(read(P/name/'audit.json')['exposures'])
print('Prior wall fingerprints checked',len(seen))
keys=set();n=0
for p in read(D/'complete.json')['shards']:
    f=D/'test'/str(p['shard'])
    assert sha(f/'hands.jsonl.gz')==p['sha'] and sha(f/'nodes.json')==p['nodes']
    keys.update(p['keys'])
    for row in read(f/'nodes.json')['roots']:
        assert n==row['id'] and (42<=row['left']<=54 if n<1024 else 28<=row['left']<=41)
        n+=1
assert n==2048 and len(keys)==6144 and not seen.intersection(keys) and keys.issubset(audit['exposures'])
z=np.load(D/'decision.npz');y=np.load(D/'y.npy').astype(float)
assert np.array_equal(y[:,:,:,3],y[:,:,:,23:].sum(-1))
assert np.array_equal(y[:,:,:,22],y[:,:,:,20]>=12)
assert np.array_equal(y[:,:,:,8],np.broadcast_to(y[:,:1,:,8],y[:,:,:,8].shape))
assert np.array_equal(y[:,:,:,8][:,:,0::2],y[:,:,:,8][:,:,1::2])
r=read(D/'effects.json')
for k in ['b19','b20','b21','raw','online','valid']:
    m=z[k]
    v=(y[m,:,2]-y[m,:,0]).sum((0,1))
    assert np.array_equal(v,r['policies'][k]['total'])
    assert m.sum()==r['policies'][k]['n']
for group,b in zip([slice(1024),slice(1024,None)],lock['strata']):
    assert all(z[k][group].sum()==b[-1] for k in ['b19','b20','b21','raw'])
assert np.array_equal(np.array(r['policies']['b21']['total'])-r['policies']['b20']['total'],r['primary']['total'])
print('PASS: 2048 histories, 6144 walls, 24576 replay records, 20 networks')

seen.update(audit['exposures'])
D=P/'confirm21'
lock=read(D/'lock.json');plan=read(D/'plan.json')
assert sha(P/'repeat21.py')==plan['code'] and sha(P/'confirm21.md')==plan['protocol']
assert sha(P/'branch21/lock.json')==plan['lock']
assert all(sha(P/f)==v for f,v in lock['code'].items())
assert sha(D/'decision.npz')==lock['decision']
audit=read(D/'audit.json')
assert audit['auditor']==sha(P/'reaudit21.py')
assert audit['sha']==sha(D/'y.npy') and audit['replayed']==12288
assert lock['parent']==plan['lock']
keys=set();n=0
for p in read(D/'complete.json')['shards']:
    f=D/'test'/str(p['shard'])
    assert sha(f/'hands.jsonl.gz')==p['sha'] and sha(f/'nodes.json')==p['nodes']
    keys.update(p['keys'])
    for row in read(f/'nodes.json')['roots']:
        assert n==row['id'] and (42<=row['left']<=54 if n<1024 else 28<=row['left']<=41)
        n+=1
assert n==2048 and len(keys)==6144 and not seen.intersection(keys) and keys.issubset(audit['exposures'])
z=np.load(D/'decision.npz');y=np.load(D/'y.npy').astype(float)
assert np.array_equal(y[:,:,:,3],y[:,:,:,23:].sum(-1))
assert np.array_equal(y[:,:,:,22],y[:,:,:,20]>=12)
assert np.array_equal(y[:,:,:,8],np.broadcast_to(y[:,:1,:,8],y[:,:,:,8].shape))
assert (z['visible']<=z['b21']).all() and z['visible'].sum()==z['matched'].sum()
r=read(D/'effects.json')
for k in ['b19','b20','b21','raw','online','valid','visible','matched']:
    m=z[k]
    v=(y[m,:,1]-y[m,:,0]).sum((0,1))
    assert np.array_equal(v,r['policies'][k]['total'])
    assert m.sum()==r['policies'][k]['n']
for group,b in zip([slice(1024),slice(1024,None)],lock['strata']):
    assert all(z[k][group].sum()==b[-1] for k in ['b19','b20','b21','raw'])
assert np.array_equal(np.array(r['policies']['b21']['total'])-r['policies']['b20']['total'],r['primary']['total'])
print('PASS: 2048 histories, 6144 walls, 12288 confirmation records')
