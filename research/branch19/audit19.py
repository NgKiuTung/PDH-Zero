from generate19 import *
import audit18
audit18.D=D
def check():
    assert digest(D/'decision.npz')==read_json(D/'lock.json')['decision']
    assert digest(here/'generate19.py')==read_json(D/'plan.json')['code']
    proofs=read_json(D/'complete.json')['shards']
    walls=set();values=[]
    with ProcessPoolExecutor(5,mp_context=multiprocessing.get_context('spawn')) as pool:
        for hashes,ys in pool.map(audit18.inspect18,proofs):
            walls.update(hashes);values.extend(ys)
    y=np.array(values);assert y.shape==(4096,1,2,23)
    np.save(D/'y.npy',y)
    atomic_json(D/'audit.json',dict(sha=digest(D/'y.npy'),replayed=8192,exposures=sorted(walls)))
if __name__=='__main__':check()
