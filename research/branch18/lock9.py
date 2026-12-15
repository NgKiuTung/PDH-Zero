from pathlib import Path
import json,hashlib
p=Path(__file__).resolve().parent
def sha(n):return hashlib.sha256((p/n).read_bytes()).hexdigest()
with (p/'branch9/plan.json').open('x') as f:
    json.dump(dict(validation=sha('validate9.py'),lock=sha('branch9/lock.json'),primary='bo vs frozen RC4.1. 5000 paired resamples and matched thinning. Diagnostics only, no promotion.'),f)
