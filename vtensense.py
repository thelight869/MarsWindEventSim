import json,csv,time
from src.aerosol import AerosolOptics
from pathlib import Path
import numpy as np,sys
sys.path.insert(0,'third_party/IEBCS/src')
from dvs_sensor import DvsSensor
from src.events import EVENT_DTYPE
d=Path('outputs/v10')/sys.argv[1]
rate=1920
base=Path('outputs/volume92/gust_front')
bg=np.load(base/'background.npz')
cam=json.load(open(base/'camera_config.json',encoding='utf-8-sig'))
op=AerosolOptics(cam,cam['aerosol']);op.set_view(bg['eye'],bg['basis'])
rgb,hdr,depth=bg['rgb'],bg['hdr'],bg['depth']
np.random.seed(42)
s=DvsSensor('98');s.initCamera(640,360,100,10,100,40,.24,.24,.01,.001,.001)
s.bgn_pos_next.fill(1000000000);s.bgn_neg_next.fill(1000000000)
events=[];j=0
f=open(d/f'light{rate}.csv','w',buffering=1);w=csv.writer(f)
w.writerow('us,opacity,opaque99,center,meanLogDelta,above24,centerDelta,count,centerEvents'.split(','))
region=np.s_[25:105,256:384]
for i in range(301):
 p=d/f'{i:03}.npy'
 for _ in range(24000):
    if p.exists():break
    time.sleep(.5)
 for tau in np.load(p)[(1920//rate-1 if i else 0)::1920//rate]:
    alpha=-np.expm1(-tau);op.opacity=lambda *args:alpha
    _,linear=op.composite(rgb,hdr.copy(),depth,[1],None)
    g=linear@np.array([.2126,.7152,.0722],'f')
    light=g.astype(float)*1e4;log=np.log1p(light);t=round(j*1e6/rate)
    if not j:s.init_image(light)
    else:
        a=s.update(light,t-prev)
        q=np.empty(a.i,EVENT_DTYPE)
        q['x'],q['y'],q['t'],q['p']=a.x[:a.i],a.y[:a.i],a.ts[:a.i],np.where(a.p[:a.i]>0,1,-1)
        events.append(q)
        delta=abs(log-last)
        w.writerow([t,alpha.mean(),(alpha>.99).mean(),alpha[region].mean(),delta.mean(),(delta>=.24).mean(),delta[region].mean(),len(q),((q['x']>=256)&(q['x']<384)&(q['y']>=25)&(q['y']<105)).sum()])
    last=log;prev=t;j+=1
 if i%15==0:print(i,j,flush=True)
assert j==10*rate+1
a=np.concatenate(events);a=a[np.argsort(a['t'],kind='stable')]
e=a[(a['t']>0)&(a['t']<=10000000)]
assert (e['x']<640).all() and (e['y']<360).all()
np.savez_compressed(d/f'IEBCS{rate}.npz',**{k:e[k] for k in 'xytp'})
print(len(e),len(a)-len(e))
