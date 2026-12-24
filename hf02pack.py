from pathlib import Path
import hashlib,zipfile
d=Path('outputs/hf02')
out=Path('../../outputs')
files=[*Path('.').glob('hf02*.py'),Path('hf02end.sh'),Path('hfStats.py'),Path('src/events.py'),*Path('memory/tasks').glob('hf02*.md'),*d.glob('*.npz'),*[p for p in d.glob('*.csv') if p.name not in ('light960.csv','light1920.csv')],*Path('logs').glob('hf02*'),Path('outputs/full99/pair01/config.json')]
dest=out/'HF2-evidence.zip'
with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
 hashes=[]
 for p in sorted(set(files)):
    b=p.read_bytes();z.writestr(str(p),b);hashes.append(hashlib.sha256(b).hexdigest()+'  '+str(p))
 z.writestr('SHA256SUMS','\n'.join(hashes)+'\n')
with zipfile.ZipFile(dest) as z:assert z.testzip() is None
print(dest.stat().st_size,len(hashes))
