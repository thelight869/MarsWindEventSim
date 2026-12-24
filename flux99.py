"""Paired face fluxes. The same face value is differenced on both sides."""
import torch as t
import triton
import triton.language as L
@triton.jit
def flux(C,M,U,F,K:L.constexpr,S:L.constexpr,W:L.constexpr,B:L.constexpr):
    i=L.program_id(0)*B+L.arange(0,B)
    q=(i//S)%W
    a=L.load(C+i-S,mask=q>0,other=0.)
    b=L.load(C+i)
    c=L.load(C+i+S,mask=q<W-1,other=0.)
    d=L.load(C+i+2*S,mask=q<W-2,other=0.)
    ma=L.load(M+i-S,mask=q>0,other=0).to(L.int1)
    mb=L.load(M+i).to(L.int1)
    mc=L.load(M+i+S,mask=q<W-1,other=0).to(L.int1)
    md=L.load(M+i+2*S,mask=q<W-2,other=0).to(L.int1)
    u=L.load(U+i)
    l=b-a
    m=c-b
    r=d-c
    sl=L.where(((l>0)&(m>0))|((l<0)&(m<0)),.5*L.where(L.abs(l)<L.abs(m),l,m),0.)
    sr=L.where(((m>0)&(r>0))|((m<0)&(r<0)),.5*L.where(L.abs(m)<L.abs(r),m,r),0.)
    f=u*L.where(u>0,b+L.where(ma,sl,0.),c-L.where(md,sr,0.))-K*m
    L.store(F+i,L.where(mb&mc,f,0.))
@triton.jit
def net(X,Y,Z,D,S:L.constexpr,W:L.constexpr,B:L.constexpr):
    i=L.program_id(0)*B+L.arange(0,B)
    a=L.load(X+i-S,mask=i>=S,other=0.)-L.load(X+i)
    a=a-L.load(Y+i)+L.load(Y+i-W,mask=(i%S)>=W,other=0.)
    a=a-L.load(Z+i)+L.load(Z+i-1,mask=i%W>0,other=0.)
    L.store(D+i,a)
def prepare(v):
    v.U=[]
    for j,(pos,neg) in enumerate(v.faces):
        u=t.zeros_like(v.c)
        u.movedim(j,0)[:-1]=pos+neg
        v.U.append(u)
    if not hasattr(v,'fluxes'):
        v.fluxes=[t.empty_like(v.c) for i in range(3)]
        v.dep_idx=(t.where(~v.open[:,:,:-1]&v.open[:,:,1:]))
        x,y,z=v.dep_idx
        v.dep_idx=(x*v.c.shape[1]+y)*v.c.shape[2]+z+1
def advance(self,fac,axis,end,closed):
    b=256;assert self.c.numel()%b==0
    grid=(self.c.numel()//b,)
    for j in range(3):
        flux[grid](self.c,self.open,self.U[j],self.fluxes[j],self.diff/self.h,self.c.stride(j),self.c.shape[j],b)
    d=self.scratch
    net[grid](*self.fluxes,d,self.c.stride(0),self.c.stride(1),b)
    if not closed:
        dep=self.settle*self.c.view(-1)[self.dep_idx]
        d.view(-1)[self.dep_idx]-=dep
        self.budget[1]+=dep.sum(dtype=t.double)*fac*self.h**3
        for j in range(3):
            for e,s in ((0,1),(-1,-1)):
                u=s*self.boundary[j][e]*self.open.select(j,e)
                outflow=(-u).clamp_min(0)*self.c.select(j,e)
                edge=d.select(j,e);edge-=outflow
                self.budget[1]+=outflow.sum(dtype=t.double)*fac*self.h**3
                if j==axis and e==end:
                    inlet=u.clamp_min(0)*self.loads[axis,end]
                    edge+=inlet
                    self.budget[0]+=inlet.sum()*fac*self.h**3
    self.c+=fac*d
