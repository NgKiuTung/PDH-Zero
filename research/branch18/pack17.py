from pathlib import Path
import hashlib,zipfile
P=Path(__file__).resolve().parent
out=P/'PDH-Branch17-Local.zip'
with zipfile.ZipFile(P/'PDH-Branch16-Local.zip') as src,zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
    for name in src.namelist():
        if 'ridge' in name.lower():continue
        data=src.read(name)
        if name.endswith('.py') and (P/name).exists():assert data==(P/name).read_bytes()
        z.writestr(name,data)
    files=[*P.glob('*17.py'),*P.glob('*17.log'),P/'Branch17.md',P/'literature17.md']
    for folder in ('branch17',):
        files.extend(f for f in (P/folder).rglob('*') if f.is_file() and f.suffix in {'.json','.pt','.gz','.jsonl','.npz','.npy','.csv','.sha256'})
    for f in files:z.write(f,f.relative_to(P))
    import sqlite3
    with sqlite3.connect(':memory:') as db:
        srcdb=sqlite3.connect((P/'fresh11/registry.sqlite3').as_uri()+'?mode=ro',uri=True)
        db.execute('create table walls(fingerprint text primary key)')
        db.executemany('insert into walls values (?)',srcdb.execute('select fingerprint from walls'))
        db.commit()
        srcdb.close()
        z.writestr('fresh11/registry.sqlite3',db.serialize())
with zipfile.ZipFile(out) as z:
    assert not z.testzip() and len(set(z.namelist()))==len(z.namelist())
    for name in ['branch17/lock.json','branch17/report.json','engine/model.pt','branch17/complete.json','branch8/lock.json','repro/retrained.json']:
        assert name in z.namelist()
with out.open('rb') as stream:sha=hashlib.file_digest(stream,'sha256').hexdigest()
out.with_suffix('.zip.sha256').write_text(sha+'  '+out.name+'\n',encoding='ascii',newline='\n')
print(out.stat().st_size,sha)
