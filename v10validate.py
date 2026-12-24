from vwind import *
import math
b=build(Transport)
raw=Raw(b);solver=mg99.Solver(b.open,.125)
def wind(t):
 air=T.empty((*b.c.shape,3),device='cuda')
 for a,h,o in zip(b.xyz.split(1048576),b.floor.split(1048576),air.view(-1,3).split(1048576)):
    v=b.wind.sample(a,t,6.8,180,h)
    v[:,2]-=b.settle;o.copy_(v)
 air[...,2]+=b.settle
 return air
print('tick,post,referencePost,rawMax,velocityRMSE,velocityRel,velocityMax',flush=True)
for tick in [2,5758,8032,13438,13568,19198]:
 t=tick/1920
 x=tick/64;k=max(0,min(297,int(x)-1))
 p=T.zeros_like(b.pressure,dtype=T.double);prev=T.zeros_like(p)
 solver.eps=.00032
 for j in range(k,k+4):
    _,prev,_,_=solver(raw.sample(j/30),b.open,prev,0)
    p.add_(prev,alpha=math.prod((x-l)/(j-l) for l in range(k,k+4) if l!=j))
 solver.eps=.001
 a=raw.sample(t);f,_,_,r=solver(a,b.open,p,0)
 u=wind(t)
 solver.eps=.0001
 g,_,_,s=solver(u,b.open,T.zeros_like(p),0)
 err=sum(((i-j)**2).sum(dtype=T.double) for i,j in zip(f,g))
 ref=sum((j*j).sum(dtype=T.double) for j in g)
 m=max(abs(i-j).max().item() for i,j in zip(f,g))
 rms=lambda y:((y**2).sum()/solver.n).sqrt().item()/.125
 print(tick,rms(r),rms(s),abs(a-u).max().item(),(err/(solver.n*3)).sqrt().item(),(err/ref).sqrt().item(),m,sep=',',flush=True)
