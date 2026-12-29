from pathlib import Path
import zipfile,hashlib
P=Path(__file__).resolve().parent
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
base=P/'PDH-Branch19-Local.zip'
delta=P/'PDH-Branch20-Update.zip'
full=P/'PDH-Branch20-Local.zip'
def merge():
    assert digest(base)=='1815dd47af3f2a0c01f6effc54f684090566d1f9a00bb6aeb3d1f51b8d577dd5'
    with zipfile.ZipFile(full,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as out:
        for src in (base,delta):
            with zipfile.ZipFile(src) as z:
                for n in z.namelist():
                    assert n not in out.NameToInfo
                    out.writestr(n,z.read(n))
    with zipfile.ZipFile(full) as z:
        assert z.testzip() is None
    full.with_suffix('.zip.sha256').write_text(digest(full)+'  '+full.name+'\n',encoding='ascii',newline='\n')
if __name__=='__main__':
    if not delta.exists():
        files=[*P.glob('*20.py'),*P.glob('*20.md'),*(P/'confirm20').rglob('*'),*(P/'branch20').rglob('*')]
        with zipfile.ZipFile(delta,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for f in sorted(files):
                if f.is_file():z.write(f,f.relative_to(P))
        print(delta.stat().st_size,digest(delta))
    merge()
