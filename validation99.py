"""Small independent sparse direct reference for the same discrete faces."""
import torch as t,numpy as np,scipy.sparse as sp,scipy.sparse.linalg as sla
from mg99 import Solver
t.set_num_threads(1)
n=(32,16,8)
x,y,z=np.indices(n)
mask=(z>0)&(((x-13)**2+(y-7)**2+z*z)>10)
u=np.random.default_rng(42).normal(size=n+(3,)).astype('f')
ix=np.full(n,-1);ix[mask]=np.arange(mask.sum())
A=sp.lil_matrix((mask.sum(),)*2)
b=np.zeros(mask.sum())
for p in zip(*np.where(mask)):
 i=ix[p]
 for j in range(3):
    for side in [-1,1]:
        q=list(p);q[j]+=side;q=tuple(q)
        if q[j]<0 or q[j]>=n[j]:
            A[i,i]+=1;b[i]-=side*u[p][j]
        elif mask[q]:
            A[i,i]+=1;A[i,ix[q]]-=1
            b[i]-=side*.5*(float(u[p][j])+u[q][j])
exact=sla.spsolve(A.tocsr(),b)
s=Solver(t.tensor(mask),.125,eps=1e-5)
f,p,r,d=s(t.tensor(u),t.tensor(mask),t.zeros(n),34)
diff=np.linalg.norm(exact-p.numpy()[mask])/np.linalg.norm(exact)
wall=[]
for j,v in enumerate(f):
 m=np.moveaxis(mask,j,0)
 wall.append(abs(np.moveaxis(v.numpy(),j,0)[1:-1][~(m[1:]&m[:-1])]).max())
print('pressure rel L2',diff,'wall',wall,'RMS',s.hist[-1],'cycles',len(s.hist)-1)
assert diff<1.e-4 and max(wall)==0
