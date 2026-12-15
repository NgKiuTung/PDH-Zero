import tarfile,time,hashlib,json,os
from pathlib import Path
root=Path(__file__).resolve().parent
B=root/'branch6-40960'
dst=root/'release6'
dst.mkdir(exist_ok=True)
def pack(name,paths):
    f=dst/(name+'.tar.gz')
    if f.exists():return
    with tarfile.open(f.with_suffix('.tmp'),'w:gz',compresslevel=3) as tf:
        for p in paths:tf.add(p,arcname=p.relative_to(root).as_posix())
    os.replace(f.with_suffix('.tmp'),f)
    print(f.name,f.stat().st_size,hashlib.sha256(f.read_bytes()).hexdigest(),flush=True)
for group,n in [('train',96),('selection',32),('validation',32)]:
    for i in range(0,n,16):
        paths=[B/group/f'shard-{j:03}' for j in range(i,i+16)]
        while not all((d/'verified.json').is_file() for d in paths):
            if (B/'STOP').exists() or 'Traceback' in (root/'generate6v2.log').read_text():raise RuntimeError('stopped')
            time.sleep(10)
        pack(f'{group}-{i:03}',paths)
while not (B/'validation-results/report.json').exists():
    if (B/'STOP').exists() or 'Traceback' in (root/'pipeline6.log').read_text():raise RuntimeError('stopped')
    time.sleep(10)
time.sleep(8)
pack('analysis',[p for p in sorted(B.iterdir()) if p.name not in ('cache','train','selection','validation')]+[root/f for f in 'generate6.py audit6.py fit6.py optimize6.py validate6.py pipeline6.sh bundle6.py parallel.py train4.py learn3.py fresh4.py fresh3.py generate6v2.log audit6.log pipeline6.log'.split()])
