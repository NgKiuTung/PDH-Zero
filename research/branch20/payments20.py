from verify20 import D
from audit6 import payment_attribution,SimpleNamespace,DIRECT_CAUSES
import gzip,json,numpy as np
z=np.load(D/'decision.npz');y=np.load(D/'y.npy')[:,0]
causes=sorted(DIRECT_CAUSES)
cols=causes+['current_discard','later_or_other','immediate_claimant_principal','immediate_claimant_share','claimant_won']
v=np.zeros((4096,2,len(cols)),dtype=int)
for j in range(256):
    f=D/'test'/str(j)
    with gzip.open(f/'hands.jsonl.gz') as g:
        for n in json.loads((f/'nodes.json').read_bytes())['roots']:
            s=n['seat'];i=n['id'];step=n['step']
            for a in range(2):
                r=json.loads(next(g));acts=r['transcript']['actions']
                tile=acts[step]['tiles'][0]
                claim=[e['claimant'] for e in r['audit']['supply_chain'] if e['external_supply'] and e['provider']==s and e['supplied_tile']==tile]
                assert len(claim)==y[i,a,8]
                v[i,a,-1]=int(bool(set(claim)&set(r['winners'])))
                assert v[i,a,-1]==y[i,a,9]
                if r['receipt'][s]>=0:continue
                for pay in payment_attribution(SimpleNamespace(**r),s)['payments']:
                    if pay['payer']!=s:continue
                    amt=pay['before_horses'];cause=pay['cause']
                    if cause in causes:
                        v[i,a,causes.index(cause)]+=amt
                        current=cause in ['ordinary_discard','discard_multi'] and all(t['kind'] in ['WIN','PASS'] for t in acts[step+1:])
                        v[i,a,-5 if current else -4]+=amt
                        if pay['winner'] in claim:v[i,a,-3]+=amt
                    elif pay['winner'] in claim:v[i,a,-2]+=amt
assert np.array_equal(v[:,:,:-5].sum(2),y[:,:,3]) and np.array_equal(v[:,:,-5:-3].sum(2),y[:,:,3])
out={'base':dict(zip(cols,v[:,0].sum(0).tolist()))}
for k in ['main512','cost512','ref19512','nohigh512','online','raw512','main256']:
    out[k]=dict(zip(cols,(v[z[k],1]-v[z[k],0]).sum(0).tolist()))
(D/'causes.json').write_text(json.dumps(out,indent=2))
print(out['main512'])
