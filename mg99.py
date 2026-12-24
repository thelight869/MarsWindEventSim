"""Masked geometric multigrid correction on the original open-face Laplacian."""
import torch as t
import torch.nn.functional as F
from projection_probe import divergence
def restrict(a):
    return F.avg_pool3d(a[None,None],2)[0,0]
def up(a):
    return F.interpolate(a[None,None],scale_factor=2,mode='trilinear',align_corners=False)[0,0]
class Level:
 def __init__(self,mask):
    self.mask=mask
    self.degree=t.zeros_like(mask,dtype=t.float32)
    for j in range(3):
        m=mask.movedim(j,0);d=self.degree.movedim(j,0)
        d[0]+=1;d[-1]+=1
        d[1:]+=m[:-1];d[:-1]+=m[1:]
    self.inv=mask.float()/self.degree.clamp_min(1)
    self.small=None
    if min(mask.shape)>3 and all(n%2==0 for n in mask.shape):
        self.small=Level(restrict(mask.float())>0)
        self.norm=self.mask.float()/up(self.small.mask.float()).clamp_min(.125)
 def residual(self,p,b):
    r=b-self.degree*p
    for j in range(3):
        x,y=p.movedim(j,0),r.movedim(j,0)
        y[:-1]+=x[1:];y[1:]+=x[:-1]
    return r*self.mask
 def cycle(self,b):
    p=b*self.inv*.8
    if self.small is None:
        for i in range(22):p+=.8*self.inv*self.residual(p,b)
        return p
    for i in range(2):p+=.8*self.inv*self.residual(p,b)
    rhs=restrict(self.residual(p,b))*4.
    p+=self.norm*up(self.small.cycle(rhs))
    for i in range(3):p+=.8*self.inv*self.residual(p,b)
    return p
def gradients(p,faces,masks):
    for j,(face,mask) in enumerate(zip(faces,masks)):
        x,u=p.movedim(j,0),face.movedim(j,0)
        u[1:-1]-=x[1:]-x[:-1];u[0]-=x[0];u[-1]+=x[-1]
        face*=mask
def initialize(v,fluid):
    faces=[];masks=[]
    for j in range(3):
        u=v[...,j].movedim(j,0);ok=fluid.movedim(j,0)
        mask=t.empty((len(u)+1,*u.shape[1:]),device=v.device,dtype=t.bool)
        mask[1:-1]=ok[1:]&ok[:-1];mask[0]=ok[0];mask[-1]=ok[-1]
        a=t.empty_like(mask,dtype=v.dtype)
        a[1:-1]=(u[:-1]+u[1:])*.5;a[0]=u[0];a[-1]=u[-1]
        masks.append(mask.movedim(0,j));faces.append((a*mask).movedim(0,j))
    return faces,masks
class Solver:
 def __init__(self,mask,h,eps=.001):
    self.level=Level(mask);self.n=mask.sum().item();self.h=h;self.eps=eps
 def __call__(self,v,fluid,pressure,steps):
    faces,masks=initialize(v,fluid)
    before=divergence(faces)
    rms=lambda x:(x.square().sum()/self.n).sqrt().item()/self.h
    target=self.eps*min(1.,rms(before))
    # Accumulate potential increments in float64, enforce stopping on actual faces.
    p=pressure.double()
    gradients(p,faces,masks)
    res=divergence(faces)
    self.hist=[rms(res)]
    history=[]
    for _ in range(40):
        if self.hist[-1]<=target:break
        correction=self.level.cycle(-res)
        # Orthogonalize in the fine-grid pressure energy norm.
        for q,aq,den in history:
            correction-=((correction*aq).sum()/den)*q
        ac=-self.level.residual(correction,0.)
        den=(correction*ac).sum()
        alpha=-(res*correction).sum()/den
        history.append((correction,ac,den));history=history[-4:]
        correction=alpha*correction
        gradients(correction,faces,masks)
        p+=correction
        res=divergence(faces)
        self.hist.append(rms(res))
    if not self.hist[-1]<=target:raise RuntimeError(self.hist)
    return faces,p,before,res
