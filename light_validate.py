import torch,numpy as np
from pathlib import Path
d=Path("outputs/light01")
state=torch.load(d/'pair240.pt',map_location='cpu')
k=state['i']
c=state[240]['c'].numpy()
a=np.load('outputs/mvp01/ray.npz')
ptr,idx,val=[a[n] for n in ('ptr','idx','val')]
tau,direct=np.load(d/'240'/f'{k:03}.npy')[-1].reshape(2,-1)
s=np.array([-.81,-.39,.56]);s/=np.linalg.norm(s)
edges=22*(np.arange(25)/24)**1.6
off=np.rint((edges[1:]+edges[:-1])[:,None]*4*s).astype('i')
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
 errors.append([abs(tau[p]-dt.sum()),abs(direct[p]-transmit@contrib)])
print(k,np.max(errors,0),np.mean(errors,0))
assert np.max(errors)<.0001
