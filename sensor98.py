"""V9.5 photoreceptor settings, native 640x360 shared HDR luminance."""
import numpy as np,sys
from pathlib import Path
sys.path[:0]=['third_party/EVIS-isaac','third_party/IEBCS/src']
from src.evis import EvisSensor
from dvs_sensor import DvsSensor
from src.events import EVENT_DTYPE
d=Path(sys.argv[1]);np.random.seed(42)
s=DvsSensor('98');s.initCamera(640,360,100,10,100,40,.24,.24,.01,.001,.001)
s.bgn_pos_next.fill(1000000000);s.bgn_neg_next.fill(1000000000)
evis=EvisSensor(.24)
streams=[[],[]]
for i in range(301):
    raw=sys.stdin.buffer.read(640*360*4)
    g=np.frombuffer(raw,np.float32).reshape(360,640)
    assert np.isfinite(g).all() and g.min()>=0
    t=round(i*1e6/30)
    streams[0].append(evis.sample(np.repeat((g+9e-5)[...,None],3,axis=2),t))
    light=g.astype(float)*1e4
    if not i:s.init_image(light)
    else:
        a=s.update(light,t-prev)
        q=np.empty(a.i,EVENT_DTYPE)
        q['x'],q['y'],q['t'],q['p']=a.x[:a.i],a.y[:a.i],a.ts[:a.i],np.where(a.p[:a.i]>0,1,-1)
        streams[1].append(q)
    prev=t
for events,tag in zip(streams,['EVIS','IEBCS']):
 a=np.concatenate(events);a=a[np.argsort(a['t'],kind='stable')]
 e=a[(a['t']>0)&(a['t']<=10000000)]
 assert (e['x']<640).all() and (e['y']<360).all()
 np.savez_compressed(d/(tag+'.npz'),**{k:e[k] for k in 'xytp'})
 print(tag,len(e),'excluded',len(a)-len(e))
