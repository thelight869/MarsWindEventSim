from mstorm_common import *
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib
files=[*Path('.').glob('mstorm*.py'),Path('mstorm_finish.sh'),Path('mvp_adapter.py'),Path('memory/tasks/mvpstorm.md'),*base.glob('*.csv'),base/'ground.npz',*folder(240).glob('*.csv'),folder(240)/'denseIEBCS1920.npz',*Path('logs').glob('mstorm*'),Path('outputs/full99/pair01/config.json'),Path('outputs/v10/scores240.csv')]
for k in ('background.npz','surface.npz','camera_config.json'):files.append(Path('outputs/mvp01')/k)
dest=out/'MVP-Storm-evidence.zip'
with ZipFile(dest,'w',ZIP_DEFLATED,compresslevel=2) as z:
 hashes=[]
 for p in sorted(set(files)):
    b=p.read_bytes();z.writestr(str(p),b);hashes.append(hashlib.sha256(b).hexdigest()+'  '+str(p))
 z.writestr('SHA256SUMS','\n'.join(hashes)+'\n')
with ZipFile(dest) as z:assert z.testzip() is None
print(dest.stat().st_size,len(hashes))
