from pathlib import Path
import numpy as np,sys,time,inspect,textwrap
from src.events import EVENT_DTYPE
sys.path.insert(0,'third_party/IEBCS/src')
import dvs_sensor
from dvs_sensor import DvsSensor
# Same full positive irradiance indexing optimization as mstorm_sensor.py.
body=textwrap.dedent(inspect.getsource(DvsSensor.update))
start=body.index("    ind = np.where(img > 0)")
stop=body.index("    img_l[ind]",start)
body=body[:start]+"    assert img.min()>0\n    ind = (...,)\n"+body[stop:]
scope=dict(vars(dvs_sensor))
exec(body,scope)
DvsSensor.update=scope['update']
base=Path('outputs/retreat01')
from iebcs_daily import CODE
code=int(sys.argv[1]) if len(sys.argv)>1 and sys.argv[1]!="--resume" else CODE;th=code/100
dest=base/str(code);dest.mkdir(exist_ok=True)
if (dest/"events.npz").exists():raise SystemExit(f"Protected existing event stream: {dest}")
np.random.seed(42)
s=DvsSensor('98');s.initCamera(640,360,100,10,100,40,th,th,.01,.001,.001)
s.bgn_pos_next.fill(1000000000);s.bgn_neg_next.fill(1000000000)
j=prev=0;events=[];start=0
if '--resume' in sys.argv:
    with np.load(dest/'checkpoint.npz') as ck:
        start=int(ck['block'])+1;j=64*(start-1)+1;prev=round((j-1)*1e6/1920)
        for k in ck.files:
            if k.startswith('state_'):setattr(s,k[6:],ck[k])
        s.time=prev
        np.random.set_state(('MT19937',ck['rng'],int(ck['pos']),int(ck['has']),float(ck['cache'])))
for i in range(start,601):
 p=(base if i>300 else Path('outputs/grain01/grain'))/f'g{i:03}.npy'
 while not p.exists():time.sleep(.5)
 for g in np.load(p):
    light=g.astype(float)*1e4;t=round(j*1e6/1920)
    if not j:s.init_image(light)
    else:
        a=s.update(light,t-prev)
        q=np.empty(a.i,EVENT_DTYPE)
        q['x'],q['y'],q['t'],q['p']=a.x[:a.i],a.y[:a.i],a.ts[:a.i],np.where(a.p[:a.i]>0,1,-1)
        events.append(q)
    prev=t;j+=1
 if i and i%15==0:
    q=np.concatenate(events);np.save(dest/f'part{i}.npy',q);events=[]
    _,rng,pos,has,cache=np.random.get_state()
    np.savez(dest/'next.npz',block=i,rng=rng,pos=pos,has=has,cache=cache,**{'state_'+k:v for k,v in vars(s).items() if isinstance(v,np.ndarray)})
    (dest/'next.npz').replace(dest/'checkpoint.npz')
    print(i,j,len(q),flush=True)
assert j==38401
a=np.concatenate([np.load(dest/f'part{i}.npy') for i in range(15,601,15)])
a=a[np.argsort(a['t'],kind='stable')]
e=a[(a['t']>0)&(a['t']<=20000000)]
assert (e['x']<640).all() and (e['y']<360).all()
with np.load('outputs/grain01/grain/10/events.npz') as old:
    for k in 'xytp':assert np.array_equal(e[k][e['t']<10000000],old[k][old['t']<10000000])
print('identical first 10s excluding seam',flush=True)
if code==24:
 with np.load('outputs/mvpstorm/240/denseIEBCS1920.npz') as z:
    for k in 'xytp':assert np.array_equal(e[k],z[k]),k
 print('exact baseline match')
np.savez_compressed(dest/'temp.npz',**{k:e[k] for k in 'xytp'})
(dest/'temp.npz').replace(dest/'events.npz')
print('done',len(e),len(a)-len(e))
