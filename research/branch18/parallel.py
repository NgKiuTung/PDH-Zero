"""Parallel execution of branch1 with unmodified model, budgets and wall identities."""
from concurrent.futures import ProcessPoolExecutor
import os,sys,time,multiprocessing
from pathlib import Path
import torch
from pdh_v2.branch import runner as r
from pdh_v2.branch.study import SEEDS, StudyConfig, fit, encode, validation, screen
from pdh_v2.table.infra_io import atomic_json,read_json,digest
from pdh_v2.table.exposure import ExposureStore

R=Path(__file__).resolve().parent
P=R.parents[1]
D=R/(r.__version__+'-study')
PILOT=R/(r.__version__+'-pilot')
N=4096
W=9
def collect(i):
    status=r.worker(P,D,'study',i,W,N)
    folder=D/f'shard-{i}'
    path=folder/'parents.jsonl'
    count=sum(1 for row in r.checked_rows(path))
    assert count==status['parents']
    status.update(audited=count,sha256=digest(path),hands=digest(folder/'hands.jsonl.gz'))
    atomic_json(folder/'verified.json',status)
    return status

def main():
    info=r.identity(P)
    pilot=read_json(PILOT/'result.json')
    assert pilot['stage']=='pilot' and pilot['parents']==128 and pilot['status']=='PASS'
    assert pilot['identity']==info and torch.cuda.is_available()
    before=time.monotonic()
    D.mkdir()
    plan=dict(stage='study',parents=N,identity=info,workers=W,seeds=SEEDS,pid=os.getpid(),
              scheduler=digest(Path(__file__)),gpu=torch.cuda.get_device_name())
    atomic_json(D/'plan.json',plan)
    with ProcessPoolExecutor(W,mp_context=multiprocessing.get_context('spawn')) as pool:
        shards=list(pool.map(collect,range(W)))
    assert sum(a['audited'] for a in shards)==N
    atomic_json(D/'collection.json',dict(**plan,shards=shards,seconds=time.monotonic()-before))
    print('AUDITED',time.monotonic()-before,flush=True)

if __name__=='__main__':
    main()
