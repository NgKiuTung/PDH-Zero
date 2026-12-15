from pathlib import Path
import json,hashlib
p=Path(__file__).resolve().parent
def sha(n):return hashlib.sha256((p/n).read_bytes()).hexdigest()
with (p/'branch11/plan.json').open('x') as f:
    json.dump(dict(validation=sha('validate11.py'),lock=sha('branch11/lock.json'),primary='bo vs Branch9, secondary vs frozen RC4.1. 5000 paired resamples and matched thinning. Diagnostics only, no promotion.'),f)
