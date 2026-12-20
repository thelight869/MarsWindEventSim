from probe_dust import *
import cv2 as cv
root=Path('outputs/motion4')
def events(k):
 if k.isdigit():
  a=np.load(root/(k+'.npz'))
  d=dv.io.MonoCameraRecording(str(Path(__import__('os').environ['MARS_AEDAT_ROOT'])/str(a['source'])))
  packets=[]
  while d.isRunning():
   q=d.getNextEventBatch()
   if q is None:break
   b=q.numpy().copy()
   if len(b):packets.append(b)
  t,x,y,p=[np.concatenate(packets)[n] for n in b.dtype.names]
  t=t/1e6-a['t'][0];y=y-33
  ts=a['ts']-a['t'][0]
  times=np.arange(0,a['t'][-1]-a['t'][0],1/60)
  u=a['wind'][abs(times[:,None]-ts).argmin(1)]
 else:
  a=np.load(root/k/'gust_front/events.npz')
  x,y,t,p=[a[n] for n in 'xytp']
  x=x*346./640;y=y*194./360;t=t/1e6-.000001
  u=np.loadtxt(root/(k+'.csv'),delimiter=',',skiprows=1)[:,3]
  times=np.arange(len(u))/60
 valid=(t>=0)&(t<len(times)/60)&(y>=0)&(y<194)
 imgs=np.zeros((len(times),194,346),np.float32)
 imgs[(t[valid]*60).astype(int),y[valid].astype(int),x[valid].astype(int)]=1
 return imgs,u
def analyze(k):
 imgs,u=events(k)
 rows=[]
 for i,(a,b) in enumerate(zip(imgs,imgs[1:])):
  aa=cv.GaussianBlur(a,(5,5),.85)
  bb=cv.GaussianBlur(b,(5,5),.85)
  m=cv.matchTemplate(bb,aa[10:-10,20:-20],cv.TM_CCORR_NORMED)
  _,q,_,(x,y)=cv.minMaxLoc(m)
  rows.append([i,u[i],a.sum(),b.sum(),x-20,y-10,q])
 a=np.array(rows);np.savetxt(root/(k+'-events.csv'),a,delimiter=',',header='frame,wind,active,next_active,dx,dy,ncc',comments='')
 b=a[(a[:,1]>=6)&(a[:,1]<8)]
 v=b[(b[:,2:4].min(1)>=30)&(b[:,6]>.15)]
 print(k,len(b),np.median(b[:,2]),len(v),np.median(v[:,4:],0).round(2) if len(v) else '-')
if __name__=='__main__':
 for k in ['control','new']+[p.stem for p in sorted(root.glob('1???.npz'))]:analyze(k)
