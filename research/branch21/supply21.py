"""Post-hoc checks. Supply is a mediator, not an attributed loss."""
import json,gzip,numpy as np
from pathlib import Path
P=Path(__file__).resolve().parent
def analyze(D):
    y=np.load(D/'y.npy')
    z=np.load(D/'decision.npz')
    size=y.shape[2]
    ids=(0,size//2)
    extra=np.zeros((*y.shape[:3],4),int)
    for j in range(128):
        f=D/'test'/str(j)
        with gzip.open(f/'hands.jsonl.gz') as g:
            for n in json.loads((f/'nodes.json').read_bytes())['roots']:
                i=n['id'];seat=n['seat']
                for world in range(3):
                    for a in range(size):
                        h=json.loads(next(g));acts=h['transcript']['actions']
                        disc=[r['tiles'][0] for r in acts[n['step']:] if r['player']==seat and r['kind']=='DISCARD']
                        chain={e['supplied_tile']:e for e in h['audit']['supply_chain'] if e['external_supply'] and e['provider']==seat}
                        assert int(disc[0] in chain)==y[i,world,a,8]
                        tail=[chain[c] for c in disc[1:] if c in chain]
                        extra[i,world,a]=[sum(c in chain for c in disc[1:3]),sum(c in chain for c in disc[3:]),int(any(e['claimant'] in h['winners'] for e in tail)),len(disc)-1]
            assert not g.read()
    out={}
    def detail(u,v,m):
        d=(y[:,:,v]-y[:,:,u])[m];q=(extra[:,:,v]-extra[:,:,u])[m]
        late=d[:,:,24:].sum(-1)
        now=d[:,:,8]
        return dict(histories=len(d),later_feed_1_2=int(q[:,:,0].sum()),later_feed_3plus=int(q[:,:,1].sum()),later_feed_winner=int(q[:,:,2].sum()),future_discards=int(q[:,:,3].sum()),later_principal_if_current_feed_changes=int(late[now!=0].sum()),later_principal_if_current_feed_same=int(late[now==0].sum()),later_principal_by_world=late.sum(0).tolist(),net_high_by_world=d[:,:,22].sum(0).tolist(),changes_of_later_principal=int((late!=0).any(1).sum()),changes_of_both=int(((late!=0)&(now!=0)).any(1).sum()))
    for k in ['b19','b20','b21','online']:
        out[k]=detail(*ids,z[k])
    if size==4:
        out['second_only']=detail(0,1,np.ones(len(y),bool))
        out['second_after_first']=detail(2,3,z['b21'])
        out['nonzero_interactions']=int(((y[:,:,3,3]-y[:,:,2,3]-y[:,:,1,3]+y[:,:,0,3])!=0).any(1).sum())
    (D/'supply.json').write_text(json.dumps(out,indent=2))
    print(D.name,out['b21'])
if __name__=='__main__':
    for name in ['branch21','confirm21']:analyze(P/name)
