from local import *
import zipfile
target=here/'PDH-Branch8-Local.zip'
with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
    for path in here.rglob('*'):
        if not path.is_file() or path.suffix not in ('.py','.md','.npy','.npz','.json','.pt','.jsonl','.gz','.csv','.log'):continue
        if path.name=='build.log':continue
        z.write(path,path.relative_to(here))
    z.write(basefile,'engine/model.pt')
    for f in [routefile,routefile.with_suffix('.pt.sha256')]+list((source/'src').rglob('*'))+list((source/'native').glob('*')):
        if f.is_file() and '__pycache__' not in f.parts:z.write(f,Path('engine')/f.relative_to(source))
with zipfile.ZipFile(target) as z:
    assert not z.testzip()
    print(target.stat().st_size,len(z.namelist()),digest(target))
