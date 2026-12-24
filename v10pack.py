from v10common import *
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib
files=[*Path('.').glob('v10*.py'),*Path('.').glob('vten*.py'),Path('vwind.py'),Path('v10end.sh'),Path('hfStats.py'),Path('src/events.py'),*Path('memory/tasks').glob('v10*.md'),*base.glob('*.csv'),*Path('logs').glob('v10*'),Path('logs/vwind'),Path('outputs/full99/pair01/config.json')]
for r in rates:
 files.extend([folder(r)/'denseIEBCS1920.npz',folder(r)/'denseLight1920.csv'])
 if r!=30:files.extend([folder(r)/'run0.csv',folder(r)/'windows10.csv'])
dest=out/'V10-evidence.zip'
with ZipFile(dest,'w',ZIP_DEFLATED,compresslevel=2) as z:
 hashes=[]
 for p in sorted(set(files)):
    b=p.read_bytes();z.writestr(str(p),b);hashes.append(hashlib.sha256(b).hexdigest()+'  '+str(p))
 z.writestr('SHA256SUMS','\n'.join(hashes)+'\n')
with ZipFile(dest) as z:assert z.testzip() is None
print(dest.stat().st_size,len(hashes))
