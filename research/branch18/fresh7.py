from generate6 import *
import generate6 as gen
import random
H=R/'branch7'
N=8192
def init7():
    gen.B=H
    prepare()
def main():
    assert r.identity(P)==read_json(B/'plan-v2.json')['identity']
    H.mkdir()
    atomic_json(H/'plan.json',dict(n=N,code=digest(Path(__file__)),runner=digest(R/'generate6.py'),
       high='winning income before horse >= 12 points; also report all wins, lost and gained principal',
       goal='protect high-value wins and earned income while reducing direct principal and actual liability; no automatic promotion',
       source='branch6 train, selection; no old validation. fresh validation only after lock',domain='branch7-high-win'))
    rows=[]
    for i in range(N):
        seed=derived_seed(i,'branch7-high-win')
        w=list(range(136));random.Random(seed).shuffle(w)
        rows.append(dict(seed=seed,id=i,wall=w,dealer=0,wall_sha256=hashlib.sha256(bytes(w)).hexdigest()))
    assert len(set(wall_fingerprint(v['wall']) for v in rows))==N
    jobs=[('validation',i//chunk,rows[i:i+chunk]) for i in range(0,N,chunk)]
    with ProcessPoolExecutor(8,initializer=init7,mp_context=multiprocessing.get_context('spawn')) as pool:
        done=list(pool.map(run,jobs))
    assert sum(v['parents'] for v in done)==N
    atomic_json(H/'complete.json',dict(shards=done,n=N))
if __name__=='__main__':main()
