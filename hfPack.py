from hfStats import d,Path
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib
out=Path('../../outputs')
files=[*Path('.').glob('hf*.py'),Path('hfEnd.sh'),*d.glob('*.csv'),*d.glob('IEBCS*.npz'),Path('outputs/full99/pair01/config.json'),Path('outputs/volumeF99pair01S/gust_front/IEBCS.npz'),Path('memory/tasks/hf01.md'),Path('memory/tasks/hf-report.md'),Path('logs/hf01'),Path('logs/hfview'),*Path('logs').glob('hfs*')]
dest=out/'HF-evidence.zip'
with ZipFile(dest,'w',ZIP_DEFLATED,compresslevel=1) as z:
 s=[]
 for p in sorted(set(files)):
    b=p.read_bytes();z.writestr(str(p),b);s.append(hashlib.sha256(b).hexdigest()+'  '+str(p))
 z.writestr('SHA256SUMS','\n'.join(s)+'\n')
with ZipFile(dest) as z:assert z.testzip() is None
print(len(s),dest.stat().st_size)
