import numpy as np
from pathlib import Path
r=np.load('outputs/mvp01/ray.npz')
p,i,v=(r[k] for k in ['ptr','idx','val'])
# sample 1 ray per 4x4 tile and reconstruct y by interpolation
y,x=np.mgrid[2:360:4,2:640:4]
j=(y*640+x).ravel()
n=p[j+1]-p[j]
ray=np.repeat(np.arange(len(j)),n)
ix=np.arange(len(ray))+np.repeat(p[j]-np.r_[0,n.cumsum()[:-1]],n)
q=i[ix];w=v[ix]
a=q//30720;b=q//96%320;c=q%96
d=np.sqrt(((a+.5)/8-40)**2+((b+.5)/8-4.7)**2+((c+.5)/8-3.45)**2)
def parts(t):
 s=np.load(f'outputs/retreat01/slice{t}.npy')
 k=b//8
 u=np.minimum(k+1,39)
 z=w*(s[a,k,c]*(1-(b%8)/8)+s[a,u,c]*((b%8)/8))
 return np.stack([np.bincount(ray,z*(d<h),minlength=len(j)).reshape(90,160) for h in (4,10,100)])
o=parts(390)
for t in [420,435,450,465]:
 v=parts(t)
 print('time',t/30)
 for sel in [np.s_[:,:120],np.s_[:,120:]]:
    h=(o-v)[:,sel[0],sel[1]].mean((1,2))
    print(h,h/h[2])
