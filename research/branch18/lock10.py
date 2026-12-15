from pathlib import Path
import json,hashlib
p=Path(__file__).resolve().parent
def sha(n):return hashlib.sha256((p/n).read_bytes()).hexdigest()
with (p/'branch10/plan.json').open('x') as f:
    json.dump(dict(validation=sha('validate10.py'),lock=sha('branch10/lock.json'),primary='bo vs Branch8, secondary vs frozen RC4.1. 5000 paired resamples and matched replacement. Diagnostics only, no promotion.'),f)
