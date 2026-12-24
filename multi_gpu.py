import torch as T,numpy as np,triton,triton.language as L
@triton.jit
def sun(C,O,Offsets,Weights):
 i=L.program_id(0)*256+L.arange(0,256)
 x=i//30720
 y=i//96%320
 z=i%96
 t=L.full((256,),0.,L.float32)
 for k in range(48):
    dx=L.load(Offsets+k*3)
    dy=L.load(Offsets+k*3+1)
    dz=L.load(Offsets+k*3+2)
    ok=(x+dx>=0)&(y+dy>=0)&(z+dz<96)
    t+=L.load(C+i+dx*30720+dy*96+dz,mask=ok,other=0.)*L.load(Weights+k)
 L.store(O+i,L.exp(-t))
@triton.jit
def view(C,S,P,I,V,O,M,R):
 p=L.program_id(0)
 a=L.load(P+p)
 b=L.load(P+p+1)
 j=a+L.arange(0,1024)
 q=L.load(I+j,mask=j<b,other=0)
 d=L.load(C+q)*L.load(V+j,mask=j<b,other=0.)
 t=L.cumsum(d,axis=0)
 w=L.exp(d-t)*(1.-L.exp(-d))
 L.store(O+p,L.sum(w*L.load(S+q),axis=0))
 L.store(R+p,L.sum(w*L.load(M+q),axis=0))
def init(a):
 global ptr,idx,val,offsets,weights
 p,i,v=[a[k] for k in ('ptr','idx','val')]
 assert np.diff(p).max()<=1024
 # y increases along every ray. Order tied cells by signed x,z travel.
 for start in range(0,230400,6400):
    l,r=p[start],p[start+6400]
    u=i[l:r]
    row=np.repeat(np.arange(start,start+6400),np.diff(p[start:start+6401]))
    key=(u//96%320)*640*96+np.where(row%640>=320,1,-1)*(u//30720)*96+np.where((179.5-row//640)>.012048*320/np.tan(np.deg2rad(44)),1,-1)*(u%96)
    order=np.lexsort((key,row))
    i[l:r]=u[order];v[l:r]=v[l:r][order]
 s=np.array([-.81,-.39,.56]);s/=np.linalg.norm(s)
 edges=22*(np.arange(49)/48)**1.6
 off=np.rint((edges[1:]+edges[:-1])[:,None]*4*s).astype('i')
 ptr,idx,val,offsets,weights=[T.from_numpy(u).cuda() for u in (p,i,v,off,np.diff(edges).astype('f'))]
@triton.jit
def diffuse(D,B,A,O):
 i=L.program_id(0)*256+L.arange(0,256)
 # half-cell from centre to face, then eight complete neighbours
 half=L.exp(-.25*L.load(D+i))
 total=L.full((256,),0.,L.float32)
 for axis in L.static_range(3):
    stride=1920 if axis==0 else (24 if axis==1 else 1)
    n=160 if axis==0 else (80 if axis==1 else 24)
    coord=i//stride%n
    for side in L.static_range(2):
        trans=half
        for k in range(1,9):
            delta=k*(2*side-1)
            j=i+delta*stride
            ok=(coord+delta>=0)&(coord+delta<n)
            f=L.load(A+j,mask=ok,other=0.)
            total+=trans*f*L.load(B+j,mask=ok,other=0.)
            trans=trans*(1.-f)
 L.store(O+i,.5*((1.-half)*L.load(B+i)+total/6.))
def render(c,tau):
 o=T.empty_like(c);q=T.empty_like(tau);r=T.empty_like(q)
 sun[(c.numel()//256,)](c,o,offsets,weights)
 def pool(x):return T.nn.functional.avg_pool3d(x.reshape(1,1,640,320,96),4)
 D=pool(c)
 B=.92*pool(c*o)/(D+1e-12)
 A=-T.expm1(-.5*D)
 total=T.zeros_like(B)
 for _ in range(3):
    out=T.empty_like(B)
    diffuse[(D.numel()//256,)](D,B,A,out)
    total+=out;B=out
 m=T.nn.functional.interpolate(total,scale_factor=4,mode='trilinear',align_corners=False)
 view[(230400,)](c,o,ptr,idx,val,q,m,r)
 return T.stack((tau,q,r))
