import numpy as np,csv,sys,cv2 as cv,time
from pathlib import Path
from src.events import EVENT_DTYPE,event_image
cv.setNumThreads(1)
out=Path('../../outputs');base=Path('outputs/mvpstorm');rates=[240]
def folder(r):return base/str(r) if r!=30 else Path('outputs/hf02')
def stream(r):
 p=folder(r)/'denseIEBCS1920.npz'
 with np.load(p) as f:
    e=np.empty(len(f['t']),EVENT_DTYPE)
    for k in 'xytp':e[k]=f[k]
 t=e['t']
 assert np.all(np.diff(t)>=0) and t[0]>0 and t[-1]<=10**7
 return e,t.copy()
frames=np.rint(np.arange(1,1201)*1e6/120).astype(int)
def waitfile(p):
 for j in range(10000):
    if p.exists():return
    time.sleep(1)
 raise TimeoutError(p)
from types import SimpleNamespace
import mvp_adapter
a=SimpleNamespace()
a.rgb,a.hdr,a.depth,a.op=mvp_adapter.load()
def photo(r,j):

 k=(j+63)//64
 p=folder(r)/f'{k:03}.npy'
 waitfile(p)
 if getattr(photo,'p',None)!=p:
    photo.block=np.load(p,mmap_mode='r');photo.p=p
 alpha=-np.expm1(-photo.block[(j-1)%64]);a.op.opacity=lambda *args:alpha
 return a.op.composite(a.rgb,a.hdr.copy(),a.depth,[1],None)[0]
if __name__=='__main__':
 r=int(sys.argv[1]);d=folder(r)/'rgb120';d.mkdir(exist_ok=True)
 for k in range(1,1201):
    p=d/f'{k}.png'
    if p.exists():continue
    pic=photo(r,16*k)
    assert cv.imwrite(str(d/'part.png'),pic[:,:,::-1],[cv.IMWRITE_PNG_COMPRESSION,1])
    (d/'part.png').replace(p)
 print(r,1200)
