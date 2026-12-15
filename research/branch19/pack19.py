from pathlib import Path
import zipfile,hashlib
P=Path(__file__).resolve().parent
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
base=P/'PDH-Branch18-Local.zip'
delta=P/'PDH-Branch19-Update.zip'
full=P/'PDH-Branch19-Local.zip'
def merge():
    assert digest(base)=='f7af2ecdc492d87fa59542e0b3dbeb6c9ed0d2d0c1222d0f35c80fcf28d4b6eb'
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
        files=[*P.glob('*19.py'),P/'literature19.md',P/'Branch19.md',*(P/'branch19').rglob('*')]
        with zipfile.ZipFile(delta,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for f in sorted(files):
                if f.is_file():z.write(f,f.relative_to(P))
        print(delta.stat().st_size,digest(delta))
    merge()
