"""Subgrid dust drift only. World-grid coordinates, no render data."""
import torch as T,numpy as np,triton,triton.language as L
rng=np.random.default_rng(42)
n=12
k=rng.normal(size=(n,3));k[:,0]=-np.abs(k[:,0])-.35
k/=np.linalg.norm(k,axis=1)[:,None]
k*=2*np.pi/rng.uniform(.40,.88,(n,1))
speed=rng.uniform(5.8,11.8,n)
phase=rng.uniform(0,2*np.pi,n)
params=T.from_numpy(np.column_stack([k,k[:,0]*speed,phase]).astype('f')).cuda()
@triton.jit
def perturb(X,Y,Z,B,P,t):
 i=L.program_id(0)*256+L.arange(0,256)
 x=(i//30720+.5)*.125-40.
 y=(i//96%320+.5)*.125-10.
 z=(i%96+.5)*.125-2.
 h=L.maximum(z-L.load(B+i//96),0.)
 u=L.load(X+i)
 # Noise scale increases with local wind and decays above the bed.
 amp=(.018+.052*L.exp(-h/1.35))*L.minimum(1.7,.5+.065*L.abs(u))
 a=L.full((256,),0.,L.float32)
 b=L.full((256,),0.,L.float32)
 c=L.full((256,),0.,L.float32)
 for m in range(12):
    kx=L.load(P+5*m)
    ky=L.load(P+5*m+1)
    kz=L.load(P+5*m+2)
    p=x*kx+y*ky+z*kz+t*L.load(P+5*m+3)+L.load(P+5*m+4)
    a+=L.sin(p+.0625*kx)
    b+=L.sin(p+.0625*ky+2.094395)
    c+=L.sin(p+.0625*kz+4.188790)
 L.store(X+i,u+amp*a)
 L.store(Y+i,L.load(Y+i)+amp*b)
 L.store(Z+i,L.load(Z+i)+.7*amp*c)
def apply(U,bed,t):
 v=[u.clone() for u in U]
 perturb[(v[0].numel()//256,)](*v,bed,params,float(t))
 return v
