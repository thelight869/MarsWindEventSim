from probe_dust import *
import cv2 as cv, imageio_ffmpeg as ff,json
from PIL import Image,ImageSequence
from src.dynamics import SpatialWind
out=Path('outputs/motion4')
cv.setNumThreads(2)
def data(k):
 if k.isdigit():
  a=np.load(out/(k+'.npz'));t=a['t']; x=a['frames'][:,33:227]
  ts=a['ts']; j=abs(t[:,None]-ts).argmin(1)
  return x,t-t[0],np.where(abs(t-ts[j])<.55,a['wind'][j],np.nan)
 if k=='beach':
  v=ff.read_frames(str(out/'beach.webm'),output_params=['-vf','scale=346:194'])
  h=next(v);print(h);x=np.array([np.frombuffer(b,np.uint8).reshape(194,346,3)[:,:,::-1] for b in v])
  return x,np.arange(len(x))/h['fps'],np.full(len(x),np.nan)
 root=out/k if k!='v3' else out.parent/'gust-front-mvp-v3/capture'
 cfg=json.load(open(out/(k+'.json') if k!='v3' else root.parent/'config.json',encoding='utf-8-sig'))
 w=SpatialWind(cfg['dynamics']['field'],np.random.SeedSequence([42,1]))
 def read(p):
  a=cv.imdecode(np.fromfile(p,np.uint8),1)
  return cv.resize(a[31:,:a.shape[1]//2],(346,194),interpolation=cv.INTER_AREA)
 x=np.array([read(p) for p in sorted((root/'gust_front/preview_frames').glob('*.png'))])
 t=np.arange(len(x))/cfg['preview_hz']
 u=[np.mean([np.linalg.norm(w.sample([[0,0,1.5]],s,7,0)) for s in np.arange(i,i+1,1/120)]) for i in range(4)]
 return x,t,np.array(u)[np.minimum(t.astype(int),3)]
def measure(x,t,u,k):
 g=np.stack([cv.cvtColor(a,cv.COLOR_BGR2GRAY) for a in x]).astype('f')
 r=g-(g[np.maximum(0,np.arange(len(g))-4)]+g[np.minimum(len(g)-1,np.arange(len(g))+4)])/2
 r-=np.median(r,axis=(1,2))[:,None,None]
 z=np.stack([cv.GaussianBlur(a,(7,7),1.25)-cv.GaussianBlur(a,(23,23),5) for a in r])
 # Match temporal texture independently in tiles with a reverse check
 def match(a,b,i,j):
  m=cv.matchTemplate(b[i-22:i+22,j-32:j+32],a[i-12:i+12,j-12:j+12],cv.TM_CCOEFF_NORMED)
  _,q,_,(dx,dy)=cv.minMaxLoc(m)
  return dx-20,dy-10,q
 rows=[]
 for n,(a,b) in enumerate(zip(z,z[1:])):
  v=[]
  for i in range(35,160,24):
   for j in range(54,293,24):
    if a[i-12:i+12,j-12:j+12].std()<.32:continue
    dx,dy,q=match(a,b,i,j)
    if (dx==0 and dy==0) or q<.60 or abs(dx)==20 or abs(dy)==10:continue
    bx,by,q2=match(b,a,i+dy,j+dx)
    if q2>=.6 and np.hypot(dx+bx,dy+by)<=1.5:v.append((dx,dy))
  p=np.array(v).reshape(-1,2)
  d=np.median(p,0) if len(p)>=3 and t[n+1]-t[n]<.045 else [np.nan]*2
  rows.append([n,t[n],t[n+1]-t[n],u[n],len(v),*d,*np.divide(d,60*(t[n+1]-t[n])),np.mean(abs(z[n])>1)])
 a=np.array(rows)
 np.savetxt(out/(k+'.csv'),a,delimiter=',',header='frame,t,dt,wind,tiles,dx,dy,dx60,dy60,contrast_area',comments='')
 print(k,len(x),np.isfinite(a[:,7]).sum(),np.nanmedian(a[:,4:],0).round(3),np.unique(u)[:6],flush=True)
 return a
if __name__=='__main__':
 pics=[]
 for k in sys.argv[1:]:
  x,t,u=data(k)
  pics.append(np.hstack([cv.convertScaleAbs(a,alpha=min(3,107/x.mean())) for a in x[::len(x)//3][:3]]))
  measure(x,t,u,k)
 cv.imwrite('check5.jpg',cv.resize(np.vstack(pics),(720,len(pics)*135)))
 im=Image.open(out/'nasa.gif')
 cv.imwrite('mars4.jpg',np.vstack([cv.resize(np.array(f.convert('L')),(640,112)) for f in ImageSequence.Iterator(im)]))
