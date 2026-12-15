from local import *
import games8 as fast
import csv,shutil,sqlite3
from pdh_v2.training.wall_registry import wall_fingerprint
V=here/'fresh'
def init8():
    global dll
    dll=os.add_dll_directory(os.path.dirname(shutil.which('g++')))
    torch.set_num_threads(1)
    r.native.configure('cpp')
    fast.base=r.load_baseline(basefile,torch.device('cpu')).requires_grad_(False).eval()
    fast.B=V
def worker(job):
    k,rows=job
    folder=V/'validation'/f'shard-{k:03}'
    folder.mkdir(parents=True)
    start=time.monotonic()
    with ExposureStore(V/'registry.sqlite3') as store:
        for j in range(0,len(rows),64):
            assert not (V/'STOP').exists()
            fast.games(rows[j:j+64],store,'validation',folder)
    p=folder/'parents.jsonl'
    hits=0
    for a,b in zip(r.checked_rows(p),rows,strict=True):
        assert a['id']==b['id'] and a['seed']==b['seed']
        hits+=int(a['node'] is not None)
    proof=dict(split='validation',shard=k,parents=len(rows),branches=hits,sha=digest(p),replays=digest(folder/'hands.jsonl.gz'),seconds=time.monotonic()-start)
    atomic_json(folder/'verified.json',proof)
    print(k,hits,round(proof['seconds'],1),flush=True)
    return proof
def main():
    V.mkdir()
    domain='branch8-local-opportunity'
    original=basefile.parents[4]/'.wall-exposures.sqlite3'
    with sqlite3.connect(original.as_uri()+'?mode=ro',uri=True) as db:
        history={a[0] for a in db.execute('select fingerprint from walls')}
    history.update(k['ordered_types_sha256'] for k in csv.DictReader((here.parent/'branch5/wall-index.csv').open()))
    with zipfile.ZipFile(here.parent/'branch6/PDH-40960-walls-v1.zip') as z:
        for part in sizes:
            history.update(wall_fingerprint(json.loads(l)['wall']) for l in z.open(part+'.jsonl'))
    for k in range(8192):
        deck=list(range(136));random.Random(derived_seed(k,'branch7-high-win')).shuffle(deck)
        history.add(wall_fingerprint(deck))
    with ExposureStore(V/'registry.sqlite3') as st:
        st.connection.executemany("insert into walls values (?,'history','local-history','import')",[(key,) for key in history])
        st.connection.commit()
    rows=[]
    for i in range(8192):
        seed=derived_seed(i,domain)
        w=list(range(136));random.Random(seed).shuffle(w)
        assert wall_fingerprint(w) not in history
        rows.append(dict(id=i,seed=seed,wall=w))
    assert len({wall_fingerprint(a['wall']) for a in rows})==8192
    atomic_json(V/'plan.json',dict(n=8192,domain=domain,known=len(history),code=digest(Path(__file__)),engine=digest(here/'games8.py'),history='available local archives only',primary='earned income, retained >=12, principal, actual responsibility, supply, tail'))
    with ProcessPoolExecutor(6,initializer=init8,mp_context=multiprocessing.get_context('spawn')) as pool:
        results=list(pool.map(worker,[(j//256,rows[j:j+256]) for j in range(0,len(rows),256)]))
    atomic_json(V/'complete.json',dict(n=8192,shards=results))
if __name__=='__main__':main()
