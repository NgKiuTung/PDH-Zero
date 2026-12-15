import tarfile,hashlib,shutil,zipfile,json,os
from pathlib import Path
root=Path(__file__).resolve().parent
os.chdir(root)
b6=root.parent/'branch6';b7=root.parent/'branch7'
def extract(path,folder,accept=lambda n:True):
    with tarfile.open(path,'r|gz') as t:
        for f in t:
            if not f.isfile() or not accept(f.name):continue
            p=(folder/f.name).resolve()
            assert folder in p.parents
            p.parent.mkdir(exist_ok=True,parents=True)
            p.write_bytes(t.extractfile(f).read())
extract(b6/'analysis.tar.gz',root)
extract(b7/'branch7-model.tar.gz',root)
extract(b7/'branch7-walls.tar.gz',root)
for part in ('train','selection'):
    for file in sorted(b6.glob(part+'-*.tar.gz')):extract(file,root)
for f in ('plan.json','done.json'):
    target=root/'branch7'/'trained'/f
    assert target.is_file(),target
print('ready')
