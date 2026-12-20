from probe_dust import *
from datetime import datetime
import cv2
out=Path('outputs/motion4')
for i,(r,a,w) in enumerate(records()):
 if not r['archive_output']:continue
 rows=list(csv.reader(open(r['archive_output'],encoding='utf-8-sig')))[1:]
 ts=np.array([datetime.fromisoformat(x[0]).timestamp() for x in rows])
 wind=np.array([float(x[14] or 0) for x in rows])
 if sum((wind>=6)&(wind<8))<2:continue
 d=dv.io.MonoCameraRecording(r['event_source'])
 frames=[];t=[]
 while d.isRunning():
  f=d.getNextFrame()
  if f is None:break
  s=f.timestamp/1e6
  if min(abs(ts[wind>=6]-s))<1.1:
   frames.append(f.image.copy());t.append(s)
 if len(t)<40:continue
 g=np.array([cv2.GaussianBlur(cv2.cvtColor(x,cv2.COLOR_BGR2GRAY).astype('f'),(9,9),2) for x in frames])
 v=np.diff(g,axis=0);v-=v.mean((1,2),keepdims=True)
 q=np.std(v,(1,2));q[np.diff(t)>.04]=0
 best=np.convolve(q,np.ones(30),'valid').argmax()+15
 print(i,len(t),np.percentile(q,[50,95]).round(2),round(t[best]-ts[0],2),flush=True)
 keep=abs(np.array(t)-t[best])<1
 np.savez(out/f'{i+1000}.npz',frames=np.array(frames)[keep],t=np.array(t)[keep],ts=ts,wind=wind,source=r['event_relative'])
