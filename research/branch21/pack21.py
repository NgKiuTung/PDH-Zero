from pathlib import Path
import zipfile,hashlib
P=Path(__file__).resolve().parent
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
base=P/'PDH-Branch20-Local.zip'
delta=P/'PDH-Branch21-Update.zip'
full=P/'PDH-Branch21-Local.zip'
def merge():
    assert digest(base)=='d3f52d4752b4a15e754e5edd57806ff820587ac7a70faf9017778097dd204c5e'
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
        files=[*P.glob('*21.py'),*P.glob('*21.md'),*(P/'branch21').rglob('*'),*(P/'confirm21').rglob('*')]
        with zipfile.ZipFile(delta,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for f in sorted(files):
                if f.is_file():z.write(f,f.relative_to(P))
        print(delta.stat().st_size,digest(delta))
    merge()
