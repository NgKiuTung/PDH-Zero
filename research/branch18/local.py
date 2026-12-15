from pathlib import Path
import sys,os
here=Path(__file__).resolve().parent
source=here/'engine' if (here/'engine').is_dir() else here.parents[2]/'PDH-Branch1'
sys.path.insert(0,str(source/'src'))
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
from eval7 import *
import train7,bo7,eval7
from pdh_v2.table.checkpoints import load_candidate
from pdh_v2.branch.model import Context
from pdh_v2.branch import runner
basefile=source/'model.pt' if (source/'model.pt').exists() else here.parents[2]/'2026-10-21/qi/work/PDH-Zero'/runner.BASE
routefile=source/'tmp/run/study/seed-66871997351946/joint/candidates/update-0002-proposal.pt'
local=here/'repro'
local.mkdir(exist_ok=True)
def inputs(project,dev):
    assert digest(routefile)==runner.OLD_HASH
    base=r.load_baseline(basefile,dev)
    model,_=load_candidate(routefile,dev)
    return base,model,Context(model.belief).to(dev).eval()
def guard():
    assert torch.cuda.mem_get_info()[0]>1024*2**20 and not (local/'STOP').exists()
def init():
    torch.cuda.set_per_process_memory_fraction(.45)
    torch.set_num_threads(2)
    guard()
    old.guard=guard
def configure():
    r.inputs=inputs
    train7.guard7=guard
    for mod in (train7,bo7,eval7):
        mod.initgpu=init
        mod.H=local
        mod.T=local/'trained'
    # Original split paths for reads, isolated output for writes.
    def load(split):
        train7.H=H
        try:return dataset(split)
        finally:train7.H=local
    for mod in (train7,bo7,eval7):mod.dataset=load
    init()
def compare(label):
    ref=np.load(H/'paired.npz')
    new=np.load(local/'paired.npz')
    assert np.array_equal(ref['results'],new['results']) and np.array_equal(ref['indices'],new['indices'])
    res=dict(max_error=float(abs(new['estimates']-ref['estimates']).max()),mean_error=float(abs(new['estimates']-ref['estimates']).mean()),
        differing_masks={k:int((new[k]!=ref[k]).sum()) for k in ['bo','random','unprotected','swap','previous','veto']},gpu=torch.cuda.get_device_name())
    print(res,flush=True)
    atomic_json(local/(label+'.json'),res)
if __name__=='__main__':
    import shutil
    configure()
    mode=sys.argv[1]
    if mode=='replay':
        local=here/'replay'
        local.mkdir(exist_ok=True)
        configure()
        for f in ['trained','complete.json','lock.json']:
            if f=='trained':shutil.copytree(H/f,local/f,dirs_exist_ok=True)
            else:shutil.copyfile(H/f,local/f)
        eval7.main()
        compare('checkpoint')
    elif mode=='train':
        shutil.copyfile(H/'complete.json',local/'complete.json')
        train7.train()
        bo7.main()
        eval7.main()
        compare('retrained')
