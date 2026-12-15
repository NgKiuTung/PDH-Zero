from pathlib import Path
import hashlib
p=Path(__file__).resolve().parent
target=p/'PDH-Branch18-Local.zip'
sha=hashlib.sha256()
tmp=target.with_suffix('.partial')
with tmp.open('wb') as w:
    for i in range(32):
        b=(p/f'PDH18.part{i:02}').read_bytes()
        sha.update(b)
        w.write(b)
if sha.hexdigest()!='f7af2ecdc492d87fa59542e0b3dbeb6c9ed0d2d0c1222d0f35c80fcf28d4b6eb':
    raise ValueError('SHA256 mismatch')
if target.exists():raise FileExistsError(target)
tmp.rename(target)
print('SHA256 OK',target)
