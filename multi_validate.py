import torch,numpy as np
from pathlib import Path
d=Path("outputs/light02")
state=torch.load(d/'pair240.pt',map_location='cpu')
k=state['i']
c=state[240]['c'].numpy()
a=np.load('outputs/mvp01/ray.npz')
ptr,idx,val=[a[n] for n in ('ptr','idx','val')]
tau,direct,multi=np.load(d/'240'/f'{k:03}.npy')[-1].reshape(3,-1)
s=np.array([-.81,-.39,.56]);s/=np.linalg.norm(s)
edges=22*(np.arange(49)/48)**1.6
off=np.rint((edges[1:]+edges[:-1])[:,None]*4*s).astype('i')
from scipy.ndimage import map_coordinates
c=c.reshape(640,320,96).astype(float)
t=np.zeros_like(c)
for v,h in zip(off,np.diff(edges)):
 dest=tuple(slice(max(0,-q),min(n,n-q)) for n,q in zip(c.shape,v))
 src=tuple(slice(max(0,q),min(n,n+q)) for n,q in zip(c.shape,v))
 t[dest]+=h*c[src]
def pool(x):return x.reshape(160,4,80,4,24,4).mean((1,3,5))
D=pool(c);B=.92*pool(c*np.exp(-t))/(D+1e-12)
half=np.exp(-.25*D);A=1-half**2
total=0
for _ in range(3):
 result=0
 for axis in range(3):
    for sign in [-1,1]:
        tr=half.copy()
        for j in range(1,9):
            a1=np.roll(A,j*sign,axis)
            a1.swapaxes(axis,0)[slice(0,j) if sign==1 else slice(-j,None)]=0
            result+=tr*a1*np.roll(B,j*sign,axis)
            tr*=1-a1
 B=.5*((1-half)*B+result/6)
 total+=B
errors=[]
for p in np.random.default_rng(42).choice(230400,1024,replace=False):
 sl=slice(ptr[p],ptr[p+1])
 cells=np.array(np.unravel_index(idx[sl],c.shape)).T
 xyz=(cells+.5)*.125+[-40,-10,-2]
 dist=np.linalg.norm(xyz-[0,-5.3,1.45],axis=1)
 order=dist.argsort()
 dt=(c.ravel()[idx[sl]]*val[sl])[order].astype(float)
 samples=cells[order,None,:]+off
 ok=((samples>=0)&(samples<c.shape)).all(-1)
 light=np.zeros(ok.shape)
 light[ok]=c[tuple(samples[ok].T)]
 transmit=np.exp(-(light*np.diff(edges)).sum(axis=1))
 contrib=-np.diff(np.exp(-np.r_[0,dt.cumsum()]))
 recv=map_coordinates(total,((cells[order]+.5)/4-.5).T,order=1,mode="nearest")
 errors.append([abs(tau[p]-dt.sum()),abs(direct[p]-transmit@contrib),abs(multi[p]-recv@contrib)])
print(k,np.max(errors,0),np.mean(errors,0))
assert np.max(errors)<.0001
