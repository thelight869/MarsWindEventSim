from vwind import *
from pathlib import Path
import eddy_drift,retreat_profile as cp
rate=240;rates=(rate,);period=1920//rate
base=Path('outputs/far01')
a=np.load('outputs/mvp01/ray.npz')
mat=T.sparse_csr_tensor(*(T.from_numpy(a[k]).cuda() for k in ['ptr','idx','val']),size=(230400,19660800),device='cuda')
terrain_data=np.load(Path('outputs/mvpstorm/ground.npz'))
floor=terrain_data['floor'];solid=terrain_data['solid']
sgsbed=T.as_tensor(solid.copy(),device="cuda",dtype=T.float32).contiguous()
def surface(x,y):
    if x.size==640*320*96:return np.repeat(floor.ravel(),96)
    return ground(x,y)
class Far(Transport):
 def fraction(self,q):
    a=((q-14.75)/2).clamp(0,1)
    return a*a*(3-2*a)
 def environment(self,x):
    return super().environment(x)*self.fraction(x[...,1])
 def supply(self,axis,end,strength):
    v=super().supply(axis,end,strength)
    return v*self.fraction(self.xyz.view(*self.c.shape,3).select(axis,end)[...,1])
b=Far(ParticleDynamics(env['dust'],env['dynamics'],42,surface),dict(cfg['volume'],cell=.125))
z=-2+(np.arange(96)+.5)*.125
fluid=z[None,None,:]>solid[:,:,None]
iz=fluid.argmax(2)
assert fluid.any(2).all()
b.open=dev(fluid)
b.erodible=dev((solid-floor<1e-4)&(z[iz]-floor<=.125001))
source=b.fraction(b.xyz.view(*b.c.shape,3)[:,:,0,1])
b.erodible &= source>0
b.bed*=source
print('source edge',14.75,'first cell',b.xyz.view(*b.c.shape,3)[:,:,0,1][b.erodible].min().item())
b.index=dev(np.arange(640*320).reshape(640,320)*96+iz)
print("air",fluid.sum(),"bed",b.erodible.sum().item(),flush=True)
b.external=True;b.init_exterior()
assert not b.c[source==0].any()
print("initial",b.initial,flush=True)
raw=Raw(b);solver=mg99.Solver(b.open,.125)
import multi_gpu;multi_gpu.init(a)
def obs(w):return multi_gpu.render(w.c,(mat@w.c.flatten()).reshape(360,640))
def save(r,i,v):
 d=base/str(r)
 np.save(d/'next.npy',v);(d/'next.npy').replace(d/f'{i:03}.npy')
group={};writer={};files=[]
keys=['c','bed','active','activity','budget','time','loads']
resume='--resume' in sys.argv;start=0;anchors={};ck=base/f'pair{rate}.pt'
if resume:
 state=T.load(ck,map_location='cuda');start=state['i']+1;anchors=state['anchors']
for r in rates:
 d=base/str(r);d.mkdir(exist_ok=True);assert resume or not (d/"000.npy").exists()
 w=copy.copy(b);group[r]=w
 for k in keys:setattr(w,k,copy.deepcopy(getattr(b,k)))
 if resume:
    for k in keys:setattr(w,k,state[r][k])
 else:save(r,0,obs(w)[None].cpu().numpy())
 f=open(d/f'run{start}.csv','x',buffering=1);files.append(f);writer[r]=csv.writer(f)
 writer[r].writerow('frame,mass,min,max,rel,added,lost,bed,wall'.split(','))
if resume:state_net=state['net'];del state
pf=open(base/f'project{rate}-{start}.csv','x',buffering=1);pw=csv.writer(pf)
pw.writerow('tick,pre,post,cycles,initial,rateSum,velocityRMS,incrementRMS'.split(','))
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
# Fixed, gently corrugated atmospheric interface. Upper levels mix first.
xx=T.arange(640,device='cuda')[:,None,None]*.125-39.9375
yy=T.arange(320,device='cuda')[None,:,None]*.125-9.9375
zz=T.arange(96,device='cuda')[None,None,:]*.125-1.9375
height=(zz-sgsbed[:,:,None]).clamp_min(0)
arrival=xx+.095*(yy-5)-.65*height+1.45*T.sin(.54*yy+.24*xx+.65*zz)+.93*T.sin(.86*xx-.93*yy+.9*zz)+.5*T.sin(1.6*zz+1.25*xx+.71*yy)
mix=(.74+.26*(height/2).clamp(0,1))*(1+.15*T.sin(1.55*yy+.55*xx-.6*zz))
del height
def local_exchange(t):
 m=((cp.front(t)-arrival)/5+.5).clamp(0,1)
 return -T.expm1(-m*m*(3-2*m)*mix*cp.exchange(t)/1920)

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
 b.boundary=[];U=[];rateSum=0
 for j,face in enumerate(faces):
    u=face.movedim(j,0)
    if j==2:
        m=b.open.movedim(j,0)
        u[1:-1]-=b.settle*(m[1:]&m[:-1]);u[0]-=b.settle*m[0];u[-1]-=b.settle*m[-1]
    rateSum+=u.max().clamp_min(0)-u.min().clamp_max(0)
    b.boundary.append((u[0].clone(),u[-1].clone()))
    v=T.zeros_like(b.c);v.movedim(j,0)[:-1]=u[1:-1];U.append(v)
 b.U=U
 ref=b.wind.sample(b.probes,b.time,6.8,180,b.surface.ravel())
 b.ratio=T.linalg.vector_norm(ref[:,:2],dim=1).view_as(b.bed)/b.critical
 b.boundaries()
 if factor<1:
    b.ratio.mul_(factor)
    for _,_,src in b.extra:src.mul_(cp.supply(b.time))
    b.extra_rate*=cp.supply(b.time)
 rateSum=rateSum.item()
 assert ((rateSum+b.settle)/b.h+6*b.diff/b.h**2)/1920<.60
 old=getattr(group[rate],'U',None)
 vr=sum((v.flatten()[::193]**2).mean() for v in U).sqrt().item()
 dv=sum(((v.flatten()[::193]-o.flatten()[::193])**2).mean() for v,o in zip(U,old)).sqrt().item() if old else 0
 dustU=eddy_drift.apply(U,sgsbed,cp.advtime((tick+4)/1920))
 if factor<1:
    for u,v in zip(dustU,U):u.lerp_(v,1-factor)
 assert ((rateSum+23+b.settle)/b.h+6*b.diff/b.h**2)/1920<.60
 pw.writerow([tick,u0,u1,len(solver.hist)-1,solver.hist[0],rateSum,vr,dv])
 for r,w in group.items():
    if tick%(1920//r)==0:
        for k in ['U','boundary','ratio','extra','extra_rate']:setattr(w,k,getattr(b,k))
        w.U=dustU
b.faces=[]
flux99.prepare(b)
for w in group.values():w.fluxes=b.fluxes;w.dep_idx=b.dep_idx
h=1/1920
t0=time.monotonic()
exchange_net=state_net if resume else 0.
exlog=open(base/f'exchange{start}.csv','x',buffering=1)
print("t,wind_scale,supply_scale,exchange_rate,net_removed",file=exlog)
for i in range(max(1,start),601):
 ys={r:[] for r in rates}
 for tick in range((i-1)*64,i*64):
    if tick%period==0:
        refresh(tick)
        if tick>=19200:weight=local_exchange((tick+4)/1920)
    for r,w in group.items():
        w.time=tick/1920;w.sources(h,0,-1,cp.supply(w.time))
        c=w.c.clone();q=w.budget.clone()
        for stage in range(2):w.advance(h/w.h,0,-1,False)
        w.c=.5*(c+w.c);w.budget=.5*(q+w.budget);w.time+=h
        if tick>=19200:
            # Book net mass change across the world-volume exchange step.

            before=w.c.sum(dtype=T.double)
            w.c.lerp_(b.c,weight)
            exchange_net=exchange_net+(before-w.c.sum(dtype=T.double))*w.h**3
        ys[r].append(obs(w))
 for r,w in group.items():
    data=T.stack(ys[r]).cpu().numpy()
    m=w.c.sum(dtype=T.double).item()*w.h**3;added,lost,bed=w.budget.tolist();rel=abs(m+lost+float(exchange_net)-added-b.initial)/(added+b.initial)
    assert rel<.0001 and data.min()>=0 and np.isfinite(data).all() and w.c.min()>=0 and (w.c*(~w.open)).max()==0
    print(w.time,cp.wind(w.time),cp.supply(w.time),cp.exchange(w.time),float(exchange_net),sep=',',file=exlog)
    save(r,i,data)
    assert not w.bed[source==0].any()
    if i%3==0:
        np.save(base/f"column{i}.npy",w.c.sum(2).cpu().numpy()*.125)
    if i%15==0:np.save(base/f"slice{i}.npy",w.c.reshape(640,320,96)[:,::8,:].cpu().numpy())
    row=[i,m,data.min(),data.max(),rel,added,lost,bed,time.monotonic()-t0]
    writer[r].writerow(row)
 print(i,rate,round(row[-1],2),len(solver.hist)-1,T.cuda.max_memory_allocated()/2**20,flush=True)
 if i%60==0:
    s={r:{k:getattr(w,k) for k in keys} for r,w in group.items()};s.update(anchors=anchors,i=i,net=float(exchange_net))
    T.save(s,ck.with_suffix('.tmp'));ck.with_suffix('.tmp').replace(ck);del s
