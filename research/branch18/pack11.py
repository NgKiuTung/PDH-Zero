from pathlib import Path
import hashlib,zipfile
P=Path(__file__).resolve().parent
out=P/'PDH-Branch11-Local.zip'
with zipfile.ZipFile(P/'PDH-Branch10-Local.zip') as src,zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
    for name in src.namelist():
        data=src.read(name)
        if name.endswith('.py') and (P/name).exists():assert data==(P/name).read_bytes()
        z.writestr(name,data)
    files=[*P.glob('*11.py'),*P.glob('*11.log'),P/'Branch11.md']
    for folder in ('branch11','fresh11'):
        files.extend(f for f in (P/folder).rglob('*') if f.is_file() and f.suffix in {'.json','.pt','.gz','.jsonl','.npz','.csv'})
    for f in files:z.write(f,f.relative_to(P))
with zipfile.ZipFile(out) as z:
    assert not z.testzip() and len(set(z.namelist()))==len(z.namelist())
    for name in ['branch11/lock.json','branch11/report.json','engine/model.pt','fresh11/complete.json','branch8/lock.json','repro/retrained.json']:
        assert name in z.namelist()
with out.open('rb') as stream:sha=hashlib.file_digest(stream,'sha256').hexdigest()
out.with_suffix('.zip.sha256').write_text(sha+'  '+out.name+'\n',encoding='ascii',newline='\n')
print(out.stat().st_size,sha)
