import os,sys,sysconfig,shutil,json,subprocess,hashlib,importlib.util
from pathlib import Path
root=Path(__file__).resolve().parents[3]/'PDH-Branch1'
sys.path.insert(0,str(root/'src'))
from pdh_v2.native.runtime import source_digest
d=root/'build/native'
d.mkdir(exist_ok=True,parents=True)
out=d/('_pdh_native'+sysconfig.get_config_var('EXT_SUFFIX'))
py=Path(sys.base_prefix)
include=Path(importlib.util.find_spec('torch').origin).parent/'include'
cmd=[shutil.which('g++'),'-O3','-std=c++20','-ffp-contract=off','-shared','-static-libgcc','-static-libstdc++','-I'+str(include),'-I'+str(py/'include'),*map(str,sorted((root/'native').glob('*.cpp'))),str(py/'libs'/('python%d%d.lib'%sys.version_info[:2])),'-o',str(out)]
assert not out.exists()
subprocess.run(cmd,check=True)
(d/'build.json').write_text(json.dumps(dict(source_sha256=source_digest(),binary_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),soabi=sysconfig.get_config_var('SOABI'),command=cmd)))
