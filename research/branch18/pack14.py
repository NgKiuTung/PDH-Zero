from pathlib import Path
import hashlib,zipfile
P=Path(__file__).resolve().parent
out=P/'PDH-Branch14-Local.zip'
with zipfile.ZipFile(P/'PDH-Branch13-Local.zip') as src,zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
    for name in src.namelist():
        data=src.read(name)
        if name.endswith('.py') and (P/name).exists():assert data==(P/name).read_bytes()
        z.writestr(name,data)
    files=[*P.glob('*14.py'),*P.glob('*14.log'),P/'Branch14.md',P/'literature14.md']
    for folder in ('branch14',):
        files.extend(f for f in (P/folder).rglob('*') if f.is_file() and f.suffix in {'.json','.pt','.gz','.jsonl','.npz','.npy','.csv'})
    for f in files:z.write(f,f.relative_to(P))
with zipfile.ZipFile(out) as z:
    assert not z.testzip() and len(set(z.namelist()))==len(z.namelist())
    for name in ['branch14/lock.json','branch14/report.json','engine/model.pt','branch14/complete.json','branch8/lock.json','repro/retrained.json']:
        assert name in z.namelist()
with out.open('rb') as stream:sha=hashlib.file_digest(stream,'sha256').hexdigest()
out.with_suffix('.zip.sha256').write_text(sha+'  '+out.name+'\n',encoding='ascii',newline='\n')
print(out.stat().st_size,sha)
