from pathlib import Path
import hashlib,zipfile
P=Path(__file__).resolve().parent
out=P/'PDH-Branch18-Local.zip'
with zipfile.ZipFile(P/'PDH-Branch17-Local.zip') as src,zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
    for name in src.namelist():
        if 'ridge' in name.lower():continue
        data=src.read(name)
        if name.endswith('.py') and (P/name).exists():assert data==(P/name).read_bytes()
        z.writestr(name,data)
    files=[*P.glob('*18.py'),*P.glob('*18.log'),P/'Branch18.md',P/'literature18.md']
    for folder in ('branch18','natural18'):
        files.extend(f for f in (P/folder).rglob('*') if f.is_file() and f.suffix in {'.json','.pt','.gz','.jsonl','.npz','.npy','.csv','.sha256'})
    for f in files:
        if f.name!='build18.py':z.write(f,f.relative_to(P))
with zipfile.ZipFile(out) as z:
    assert not z.testzip() and len(set(z.namelist()))==len(z.namelist())
    for name in ['branch18/lock.json','branch18/effects.json','natural18/effects.json','engine/model.pt','branch17/complete.json','branch8/lock.json','repro/retrained.json']:
        assert name in z.namelist()
with out.open('rb') as stream:sha=hashlib.file_digest(stream,'sha256').hexdigest()
out.with_suffix('.zip.sha256').write_text(sha+'  '+out.name+'\n',encoding='ascii',newline='\n')
print(out.stat().st_size,sha)
