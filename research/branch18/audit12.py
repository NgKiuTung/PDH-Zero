from model12 import *
from pdh_v2.training.wall_registry import exposed_walls
from collections import Counter
def inspect(job):
    i,split=job
    f=D/split/f'{i}.jsonl.gz'
    assert digest(f)==read_json(f.with_suffix('.json'))['sha']
    hashes=set();n=0
    with gzip.open(f) as stream:
        for line in stream:
            h=json.loads(line);t=h['transcript']
            replay_hand(HandTranscript.from_json(json.dumps(t).encode()))
            hashes.update(wall_fingerprint(wall) for _,wall in exposed_walls(t,h['audit']))
            n+=1
    return hashes,n
def main():
    plan=read_json(D/'plan.json')
    assert len(set(plan['walls']))==2560
    roots=set()
    for split in ['train','test']:
        for r in read_json(D/split/'nodes.json')['roots']:
            roots.add(tuple(sorted(c//4 for c in r['cards'])))
    assert len(roots)==512
    allwalls=set();n=0
    with ProcessPoolExecutor(4,mp_context=multiprocessing.get_context('spawn')) as pool:
        for hashes,count in pool.map(inspect,[(i,'train' if i<32 else 'test') for i in range(64)]):
            allwalls.update(hashes);n+=count
    assert n==5120 and set(plan['walls'])<=allwalls
    y=np.load(D/'train.npy')
    d=y[:,:,1]-y[:,:,0]
    a=d[:,:3].mean(1);b=d[:,3:].mean(1)
    stability={}
    for j in [20,3,22,7,8,9]:
        nz=(a[:,j]!=0)&(b[:,j]!=0)
        stability[j]=dict(both=int(nz.sum()),agree=int((a[:,j]*b[:,j]>0).sum()),corr=float(np.corrcoef(a[:,j],b[:,j])[0,1]) if a[:,j].std()*b[:,j].std()>0 else None)
    atomic_json(D/'audit.json',dict(replayed=n,exposures=sorted(allwalls),stability=stability))
    print(n,len(allwalls),stability)
if __name__=='__main__':main()
