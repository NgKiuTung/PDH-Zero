"""Validate archived walls and payments. No model calls."""
from generate6 import *
from learn3 import ledger
from types import SimpleNamespace
from pdh_v2.training.loss_attribution import payment_attribution
from pdh_v2.training.responsibility_metrics import DIRECT_CAUSES
import csv
L=B/'audit'
COLS='income direct share principal horse direct_hand score win feed feed_winner any_winner_feed linked_share supplied_groups open_kong next across previous potential_up qualified_loss direct_to_fed'.split()
def measure(rec,seat,node):
    out=ledger(rec,seat)
    chain=[e for e in rec['audit']['supply_chain'] if e['external_supply'] and e['provider']==seat]
    assert len({e['supplied_tile'] for e in chain})==len(chain)
    winners=set(rec['winners'])
    fed={e['claimant'] for e in chain}
    linked=int(bool(winners & fed))
    now=[]
    if node:
        card=rec['transcript']['actions'][node['step']]['tiles'][0]
        now=[e for e in chain if e['supplied_tile']==card]
    assert len(now)<=1
    risk=[int(any(e['claimant']==(seat+k)%4 for e in now)) for k in range(1,4)]
    up=loss=0
    if now:
        e=now[0]
        start=e['routes_before'];end=e['routes_after']
        up=int(max(end['potentials'])>max(start['potentials'])+1e-6)
        loss=int(any(a>b for a,b in zip(start['qualifications'],end['qualifications'])))
    assoc=0
    if linked and out[1]:
        assoc=sum(p['amount'] for p in payment_attribution(SimpleNamespace(**rec),seat)['payments']
            if p['payer']==seat and p['winner'] in fed and p['cause'] in DIRECT_CAUSES)
    result=out+[len(now),int(any(e['claimant'] in winners for e in now)),linked,out[2]*linked,len(chain),
                int(bool(now) and now[0]['kind']=='OPEN_KONG')]+risk+[up,loss,assoc]
    assert len(result)==len(COLS) and result[1]==result[3]+result[4] and result[6]==result[0]-result[1]-result[2]
    return result
def verify(job):
    split,i,src=job
    path=B/split/f'shard-{i:03}'
    info=read_json(path/'verified.json')
    assert digest(path/'parents.jsonl')==info['sha'] and digest(path/'hands.jsonl.gz')==info['replays']
    entries=[]
    with gzip.open(path/'hands.jsonl.gz') as stream,(path/'parents.jsonl').open() as f:
        for line,v in zip(f,src,strict=True):
            row=json.loads(line)
            seat=row['seat'];node=row['node']
            assert row['id']==v['id'] and row['seed']==v['seed']
            assert len(row['digests'])==1+int(bool(node))
            outcomes=[]
            for rank,key in enumerate(row['digests']):
                rec=json.loads(next(stream))
                tr=rec['transcript']
                assert tr['state_sha256']==key and rec['audit']['session_seed']==v['seed']
                assert tr['wall']==v['wall'] and tr['dealer']==v['dealer'] and sum(rec['receipt'])==0
                assert hashlib.sha256(bytes(tr['wall'])).hexdigest()==v['wall_sha256']
                out=measure(rec,seat,node)
                if node:assert node['labels'][rank]==out[:3] and 0<=node['gap']<.35
                outcomes.append(out)
            entries.append([v['id'],seat,row['phase'],int(bool(node)),*outcomes[0],*outcomes[-1]])
        assert not stream.read()
    f=L/f'{split}-{i:03}.npy'
    np.save(f,np.asarray(entries,dtype=np.int64))
    return dict(split=split,shard=i,hash=digest(f),parents=len(entries),pairs=info['branches'])
def main():
    plan=read_json(B/'plan-v2.json')
    assert digest(Z)==plan['archive'] and r.identity(P)==plan['identity']
    assert digest(R/'generate6.py')==plan['code']
    L.mkdir()
    seen=set();jobs=[]
    with zipfile.ZipFile(Z) as z:
        for split,n in sizes.items():
            rows=[json.loads(l) for l in z.open(split+'.jsonl')]
            for row in rows:
                fp=wall_fingerprint(row['wall'])
                assert fp not in seen
                seen.add(fp)
            for j in range(0,n,chunk):jobs.append((split,j//chunk,rows[j:j+chunk]))
    assert len(seen)==40960
    pending=list(jobs);results=[]
    with ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('spawn')) as pool:
        while pending:
            if (B/'STOP').exists():raise RuntimeError('stopped')
            ready=[j for j in pending if (B/j[0]/f'shard-{j[1]:03}'/'verified.json').exists()]
            if not ready:
                if not Path('/proc/3539').exists() and not (B/'complete.json').exists():raise RuntimeError('generation exited early')
                time.sleep(12);continue
            results.extend(pool.map(verify,ready))
            for j in ready:pending.remove(j)
            print('checked',len(results),flush=True)
    for i in range(120):
        if (B/'complete.json').exists():break
        time.sleep(2)
    assert read_json(B/'complete.json')['parents']==sum(v['parents'] for v in results)==40960
    atomic_json(L/'passed.json',dict(code=digest(Path(__file__)),columns=COLS,shards=results,parents=len(seen),alternatives=sum(v['pairs'] for v in results)))
if __name__=='__main__':main()
