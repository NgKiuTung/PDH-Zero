import tarfile,hashlib,json,time
from pathlib import Path
root=Path(__file__).resolve().parent
d=root/'branch7'
for _ in range(180):
    if (d/'report.json').is_file():break
    if 'Traceback' in (d/'eval.log').read_text():raise RuntimeError('check eval.log')
    time.sleep(3)
assert (d/'report.json').is_file()
for suffix,files in [('model',[p for p in d.iterdir() if p.name not in ('cache','validation')]+[root/s for s in 'fresh7.py train7.py bo7.py eval7.py pack7.py fresh7.log'.split()]),('walls',[d/'validation'])]:
    p=root/f'branch7-{suffix}.tar.gz'
    with tarfile.open(p,'x:gz',compresslevel=3) as z:
        for f in files:z.add(f,arcname=f.relative_to(root).as_posix())
    print(p.name,p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest(),flush=True)
