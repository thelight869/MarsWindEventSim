from vwind import *
from pathlib import Path
import eddy_drift,retreat_profile as cp
rate=240;rates=(rate,);period=1920//rate
base=Path('outputs/pairwind')
terrain_data=np.load(Path('outputs/mvpstorm/ground.npz'))
floor=terrain_data['floor'];solid=terrain_data['solid']
sgsbed=T.as_tensor(solid.copy(),device="cuda",dtype=T.float32).contiguous()
def surface(x,y):
    if x.size==640*320*96:return np.repeat(floor.ravel(),96)
    return ground(x,y)
b=Transport(ParticleDynamics(env['dust'],env['dynamics'],42,surface),dict(cfg['volume'],cell=.125))
z=-2+(np.arange(96)+.5)*.125
fluid=z[None,None,:]>solid[:,:,None]
iz=fluid.argmax(2)
assert fluid.any(2).all()
b.open=dev(fluid)
b.erodible=dev((solid-floor<1e-4)&(z[iz]-floor<=.125001))
b.index=dev(np.arange(640*320).reshape(640,320)*96+iz)
print("air",fluid.sum(),"bed",b.erodible.sum().item(),flush=True)
b.external=True;b.init_exterior()
raw=Raw(b);solver=mg99.Solver(b.open,.125)
anchors={}
def seed(t):
 k=max(0,min(297 if t<300 else 597,int(t)-1))
 if k>max(anchors,default=k)+1:k=max(anchors)
 for j in list(anchors):
    if j<k:del anchors[j]
 for j in range(k,k+4):
    if j not in anchors:
        solver.eps=.00032
        _,p,_,_=solver(raw.sample(j/30),b.open,anchors.get(j-1,b.pressure).clone(),0)
        anchors[j]=p
 solver.eps=.001
 y=t-k
 p=T.zeros_like(anchors[k])
 for j in range(4):
    coef=math.prod((y-l)/(j-l) for l in range(4) if j!=l)
    if coef:p.add_(anchors[k+j],alpha=coef)
 return p
import math
def refresh(tick):
 b.time=tick/1920
 p=seed(tick/64)
 faces,_,pre,post=solver(raw.sample(b.time),b.open,p,0)
 R=lambda x:((x*x).sum()/solver.n).sqrt().item()/.125
 u0,u1=R(pre),R(post)
 assert u1<=.001 and u1<=.001*u0
 factor=cp.wind(b.time)
 if factor<1:
    for face in faces:face.mul_(factor)
 # Face velocities are shared only at common timestamps.
 return [*T.stack(probe.sample(faces)+other.sample(faces)).tolist(),u0,u1]
from wind_meter import WindMeter
probe=WindMeter(fluid)
from probe_points import locations
other=WindMeter(fluid,locations[1])
print(locations,flush=True)
logs=[np.genfromtxt('outputs/'+s,delimiter=',',names=True) for s in ['sgs02/project240-0.csv','retreat01/project240-286.csv']]
ref=np.concatenate([logs[0],logs[1][logs[1]['tick']>=19200]])
assert np.array_equal(ref['tick'],np.arange(4800)*8)
with open(base/'probe.csv','x',buffering=1) as f:
 out=csv.writer(f);out.writerow('time_s,u,v,w,x2,y2,z2,pre,post,delta_pre,delta_post'.split(','))
 for j,r in enumerate(ref):
    u,v,w,x2,y2,z2,a,c=refresh(j*8)
    out.writerow([j/240,u,v,w,x2,y2,z2,a,c,a-r['pre'],c-r['post']])
    if j%240==0:print(j/240,u,v,w,x2,y2,z2,c-r['post'],flush=True)
