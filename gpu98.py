"""CUDA port for the V9.7 MUSCL / regional inflow configuration only."""
from base98 import *
import torch as T
from gpu_wind import DeviceWind
from projection_probe import project
def dev(x):return T.as_tensor(np.array(x,copy=True),device='cuda')
class Full(DustVolume):
 def __init__(self,dust,config):
    super().__init__(dust,config)
    if not (self.second and self.pressure_steps and self.response and self.patch_seed is not None and self.cfg.get('structured') and not self.cfg.get('front_profile') and not self.fold):raise ValueError('Expected volume92 recipe')
    self.wind=DeviceWind(self.field)
    for k in 'xyz floor probes surface c pressure open erodible bed activity active'.split():setattr(self,k,dev(getattr(self,k)))
    self.index=dev(np.ravel_multi_index(self.ground_index,self.c.shape))
    self.budget=T.zeros(3,dtype=T.double,device='cuda')
    self.last_n=0
    self.scratch=T.empty_like(self.c)
    self.slope=T.empty_like(self.c)
 def refresh(self,speed,angle):
    air=T.empty((*self.c.shape,3),device='cuda')
    for a,b,o in zip(self.xyz.split(1048576),self.floor.split(1048576),air.view(-1,3).split(1048576)):
        v=self.wind.sample(a,self.time,speed,angle,b)
        v[:,2]-=self.settle
        o.copy_(v)
    air[...,2]+=self.settle
    faces,self.pressure,pre,post=project(air,self.open,self.pressure,self.pressure_steps)
    self.div=T.stack([((x*x*self.open).sum()/self.open.sum()).sqrt()/self.h for x in (pre,post)])
    self.faces=[];self.boundary=[];rate=0.
    for j,face in enumerate(faces):
        u=face.movedim(j,0)
        if j==2:
            ok=self.open.movedim(j,0)
            u[1:-1]-=self.settle*(ok[1:]&ok[:-1])
            u[0]-=self.settle*ok[0];u[-1]-=self.settle*ok[-1]
        rate=rate+u.max().clamp_min(0)-u.min().clamp_max(0)
        self.boundary.append((u[0],u[-1]))
        self.faces.append((u[1:-1].clamp_min(0),u[1:-1].clamp_max(0)))
    ref=self.wind.sample(self.probes,self.time,speed,angle,self.surface.ravel())
    self.ratio=T.linalg.vector_norm(ref[:,:2],dim=1).view_as(self.bed)/self.critical
    self.face_rate=rate.item()
    self.last=self.time;self.controls=speed,angle
 def patches(self,axis):
    shape=self.c.movedim(axis,0).shape[1:];field=0.
    for level,(span,height,period) in enumerate(((2.2,1.05,.72),(.82,.49,.31))):
        k,f=divmod(self.time/period,1.)
        for index,w in ((int(k),1-f),(int(k)+1,f)):
            key=axis,level,index
            if key not in self.patch_cache:
                self.patch_cache.pop((axis,level,index-2),None)
                rng=np.random.default_rng([self.patch_seed,axis,level,index])
                u,v=[(np.arange(n)+.5)*self.h/l for n,l in zip(shape,(span,height))]
                a=dev(rng.normal(size=(int(u[-1])+2,int(v[-1])+2)))
                u,v=dev(u),dev(v);i,j=u.long(),v.long()
                b=a[i]+(u-i)[:,None]*(a[i+1]-a[i])
                self.patch_cache[key]=b[:,j]+(v-j)*(b[:,j+1]-b[:,j])
            field=field+w*self.patch_cache[key]/float(np.hypot(f,1-f))
    return (.88*field).clamp(-2,2).exp()
 def supply(self,axis,end,strength):
    p=self.xyz.view(*self.c.shape,3).select(axis,end)
    y,z=p[...,1-axis],p[...,2]
    phase=self.time-self.cfg['onset']+self.cfg['tilt']*(y-9)
    gate=(T.minimum(phase,self.cfg['duration']-phase)/self.cfg['ramp']).clamp(0,1)
    gate=gate*gate*(3-2*gate)
    texture=1+.22*T.sin(y*1.4+z*2+phase*3)+.15*T.sin(y*3-z*4+phase*6)
    fold=.35*T.sin(.8*y+2.8*phase+.7*z)
    band=T.sin(2.5*z+.52*y+fold+1.8*phase)
    streak=T.sin(5*z+.82*y+2*fold-3*phase)
    texture*=(1+.63*band)*(1+.38*streak)
    envelope=strength*self.cfg['extinction']*gate*T.exp(-z.clamp_min(0)/6)
    u=((1 if end==0 else -1)*self.boundary[axis][end]).clamp_min(0)*self.open.select(axis,end)
    patch=envelope*self.patches(axis)
    return patch*((u*envelope*texture).sum()/(u*patch).sum().clamp_min(1e-200))
 def sources(self,dt,axis,end,strength):
    r=self.response;ratio=self.ratio
    self.active=((ratio>1)|(self.active&(ratio>r['stop_ratio'])))&self.erodible
    target=self.lift_rate*T.where(self.active,(ratio**2-r['stop_ratio']**2).clamp_min(0),0.)
    tau=T.where(target>self.activity,target.new_tensor(r['rise_s']),target.new_tensor(r['decay_s']))
    weight=-T.expm1(-dt/tau)
    mean=target+(self.activity-target)*weight*tau/dt
    self.activity+=(target-self.activity)*weight
    rate=mean.clamp_min(0)*(ratio/r['stop_ratio']).clamp_max(1)
    target=self.supply(axis,end,strength)
    if (axis,end) not in self.loads:self.loads[axis,end]=T.zeros_like(target)
    load=self.loads[axis,end]
    tau=T.where(target>load,target.new_tensor(r['inflow_rise_s']),target.new_tensor(r['inflow_decay_s']))
    load+=(target-load)*(-T.expm1(-dt/tau))
    release=self.bed*(-T.expm1(-rate*strength*dt))*self.erodible
    self.bed-=release
    c=self.c.view(-1);c[self.index]=(c[self.index]+release/self.h).float()
    amount=release.sum()*self.h**2
    self.budget[0]+=amount;self.budget[2]+=amount
 def step(self,dt,speed,angle,strength,closed=False):
    if dt<0 or strength<0 or not np.isfinite([dt,speed,angle,strength]).all():raise ValueError
    heading=np.array([np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))])
    axis=int(np.argmax(abs(heading)));end=0 if heading[axis]>0 else -1
    if self.time-self.last>=self.cfg['refresh_interval_s'] or (speed,angle)!=self.controls:self.refresh(speed,angle)
    rate=(self.face_rate+self.settle)/self.h+6*self.diff/self.h**2
    n=max(1,int(np.ceil(rate*dt/.60)))
    if dt==0:return
    self.last_n=n
    for _ in range(n):
        if not closed:self.sources(dt/n,axis,end,strength)
        initial=self.c.clone();old=self.budget.clone()
        for stage in range(2):self.advance(dt/n/self.h,axis,end,closed)
        self.c=.5*(initial+self.c);self.budget=.5*(old+self.budget)
        self.time+=dt/n
 def advance(self,fac,axis,end,closed):
    change=self.scratch.zero_()
    for j,(pos,neg) in enumerate(self.faces):
        c=self.c.movedim(j,0);d=change.movedim(j,0);ok=self.open.movedim(j,0)
        slope=self.slope.movedim(j,0)
        slope[0].zero_();slope[-1].zero_()
        delta=c[1:]-c[:-1];l,r=delta[:-1],delta[1:]
        slope[1:-1]=.25*(l.sign()+r.sign())*T.minimum(abs(l),abs(r))*(ok[:-2]&ok[1:-1]&ok[2:])
        flux=pos*(c[:-1]+slope[:-1])+neg*(c[1:]-slope[1:])
        flux+=self.diff/self.h*(c[:-1]-c[1:])*(ok[:-1]&ok[1:])
        d[:-1]-=flux;d[1:]+=flux
        if closed:continue
        if j==2:
            dep=self.settle*c[1:]*(~ok[:-1]);d[1:]-=dep
            self.budget[1]+=dep.sum(dtype=T.double)*fac*self.h**3
        for e,s in ((0,1),(-1,-1)):
            u=s*self.boundary[j][e]*ok[e]
            outflow=(-u).clamp_min(0)*c[e];d[e]-=outflow
            self.budget[1]+=outflow.sum(dtype=T.double)*fac*self.h**3
            if j==axis and e==end:
                inlet=u.clamp_min(0)*self.loads[axis,end];d[e]+=inlet
                self.budget[0]+=inlet.sum()*fac*self.h**3
    self.c+=fac*change
