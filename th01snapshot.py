from th01common import *
import hashlib
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
    while b:=f.read(1048576):h.update(b)
 return h.hexdigest()
with open(root/'inputs.sha256','w') as f:
 for p in [*sorted(folder(240).glob('[0-9][0-9][0-9].npy')),folder(240)/'denseIEBCS1920.npz',folder(240)/'denseLight1920.csv',folder(240)/'windows10.csv',*sorted(Path('outputs/mvp01').glob('*.npz')),Path('third_party/IEBCS/src/dvs_sensor.py')]:
    print(sha(p),p,file=f)
