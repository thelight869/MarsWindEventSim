from probe_dust import *
from datetime import datetime
import cv2
out=Path('outputs/motion4')
out.mkdir(exist_ok=True)
for i,(r,a,w) in enumerate(records()):
 if i not in [154,156,98,157,179]: continue
 rows=list(csv.reader(open(r['archive_output'],encoding='utf-8-sig')))[1:]
 ts=np.array([datetime.fromisoformat(x[0]).timestamp() for x in rows])
 wind=np.array([float(x[14] or 0) for x in rows])
 start=ts[np.argmax(np.convolve(((wind>=6)&(wind<8)).astype(int),np.ones(4),'valid'))]-.45
 d=dv.io.MonoCameraRecording(r['event_source'])
 frames=[]; t=[]
 while d.isRunning():
  f=d.getNextFrame()
  if f is None:break
  s=f.timestamp/1e6
  if s<start:continue
  if s>start+4.1:break
  frames.append(f.image.copy());t.append(s)
 print(i,r['event_relative'],len(t),wind[(ts>start)&(ts<start+4)],flush=True)
 if t:np.savez(out/f'{i}.npz',frames=frames,t=t,ts=ts,wind=wind,source=r['event_relative'])
