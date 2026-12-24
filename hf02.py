from run99 import *
from pathlib import Path
d=Path('outputs/hf02')
a=np.load(Path('outputs/hf01/ray.npz'))
mat=T.sparse_csr_tensor(*(T.from_numpy(a[k]).cuda() for k in ['ptr','idx','val']),size=(230400,19660800),device='cuda')
b=build(Transport);b.external=True;b.init_exterior()
solver=mg99.Solver(b.open,.125);gpu98.project=solver
def obs():return (mat@b.c.flatten()).reshape(360,640)
for i in range(301):
 if i!=1:b.refresh(6.8,180)
 pre,post=b.div.tolist()
 assert post<=.001 and post<=.001*pre
 b.boundaries()
 n=max(1,int(np.ceil(((b.face_rate+b.settle)/b.h+6*b.diff/b.h**2)*(1/30)/.60)))
 assert n<=64;n=64
 if not i:arr=obs()[None]
 else:
    h=(1/30)/n
    ys=[]
    for j in range(n):
        b.sources(h,0,-1,1)
        c=b.c.clone();q=b.budget.clone()
        for stage in range(2):b.advance(h/b.h,0,-1,False)
        b.c=.5*(c+b.c);b.budget=.5*(q+b.budget);b.time+=h
        ys.append(obs())
    arr=T.stack(ys)
 data=arr.cpu().numpy()
 ref=np.load('outputs/volumeF99pair01S/gust_front/optical_depth/%06d.npy'%i)
 err=abs(data[-1]-ref)
 m=b.c.sum(dtype=T.double).item()*b.h**3;added,lost,_=b.budget.tolist();rel=abs(m+lost-added-b.initial)/(added+b.initial)
 print(i,n,post,err.max(),err.mean(),rel,flush=True)
 assert rel<.0001 and data.min()>=0 and np.isfinite(data).all()
 np.save(d/'tmp.npy',data);(d/'tmp.npy').replace(d/f'{i:03}.npy')
