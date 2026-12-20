from event_motion import *
import json
from src.dynamics import SpatialWind
cv.setNumThreads(1)
def pairs(k):
 if k.isdigit():
  a=np.load(root/(k+'.npz'))
  d=dv.io.MonoCameraRecording(str(Path(__import__('os').environ['MARS_AEDAT_ROOT'])/str(a['source'])))
  packets=[]
  while d.isRunning():
   q=d.getNextEventBatch()
   if q is not None and len(q):packets.append(q.numpy().copy())
  b=np.concatenate(packets)
  t,x,y,p=[b[n] for n in b.dtype.names]
  t=t/1e6;y=y.astype(int)-33
  ts=a['ts'];u=a['wind']
  starts=ts[(u>=6)&(u<8)]
  starts=starts[(starts>t.min()+.5)&(starts<t.max()-.5)]
 else:
  a=np.load(root/k/'gust_front/events.npz')
  x,y,t,p=[a[n] for n in 'xytp']
  x=x*346./640;y=y*194./360;t=t/1e6-.000001
  ts=starts=np.arange(4)+.5
  w=SpatialWind(json.loads((root/(k+'.json')).read_text(encoding='utf-8-sig'))['dynamics']['field'],np.random.SeedSequence([42,1]))
  u=np.array([np.mean([np.linalg.norm(w.sample([[0,-2.8,1.5]],s,6.8,180)) for s in i+np.arange(120)/120]) for i in range(4)])
 for s in starts:
  m=(t>=s-.5)&(t<s+.5)&(y>=0)&(y<194)
  imgs=np.zeros((60,194,346,2),np.float32)
  imgs[((t[m]-s+.5)*60).astype(int),y[m].astype(int),x[m].astype(int),(p[m]>0).astype(int)]=1
  yield s,u[abs(ts-s).argmin()],imgs
def lag(a,b):
 m=cv.matchTemplate(cv.copyMakeBorder(b,14,14,42,42,cv.BORDER_CONSTANT),a,cv.TM_CCORR)
 m/=max(1e-8,cv.norm(a)*cv.norm(b))
 _,q,_,(x,y)=cv.minMaxLoc(m)
 return x-42,y-14,q
def evaluate(k):
 rows=[]
 for s,u,imgs in pairs(k):
  z=[cv.GaussianBlur(a,(5,5),.85) for a in imgs]
  for i in range(59):
   n=min(imgs[i].sum(),imgs[i+1].sum())
   dx,dy,q=lag(z[i],z[i+1])
   null=lag(z[i],z[(i+25)%60])[2]
   rows.append([s,i,u,n,dx,dy,q,null,int(n>=15 and q>=.15 and q>null+.05 and abs(dx)<42 and abs(dy)<14 and (dx or dy)!=0)])
 if not rows:return
 a=np.array(rows);v=a[a[:,-1]>0]
 np.savetxt(root/(k+'-lag.csv'),a,delimiter=',',header='second,frame,wind,min_active,dx,dy,correlation,shifted,valid',comments='')
 print(k,len(a),len(v),np.median(a[:,3]),np.round(np.percentile(v[:,4],[25,50,75]),1) if len(v) else '-',flush=True)
if __name__=='__main__':
 for k in sys.argv[1:]:evaluate(k)
