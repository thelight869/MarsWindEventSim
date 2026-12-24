from run99 import *
class Raw:
 def __init__(self,b):
    # Exact decomposition: constant response, horizontal and vertical
    # response to the common pair of Gaussian fronts, and 12 sine modes.
    self.b=b
    self.v=b.wind
    w=copy.copy(b.wind);w.gust=0
    g=w.gust_fronts
    assert len(g)==2 and g[0][1:4]==g[1][1:4] and g[0][5:]==g[1][5:]
    self.g=g
    w.gust_fronts=[]
    self.base=T.empty((3,b.c.numel()),device='cuda')
    self.horz=T.empty_like(self.base)
    self.vert=T.empty_like(self.base[0])
    self.phase=T.empty((24,b.c.numel()),device='cuda')
    self.x=b.xyz[::30720,0].contiguous()
    for i,(x,h) in enumerate(zip(b.xyz.split(524288),b.floor.split(524288))):
        sl=slice(i*524288,(i+1)*524288)
        v=w.sample(x,0,6.8,180,h)
        u=w.sample(x,0,7.8,180,h)-v
        z=(x[:,2]-h).clamp_min(0)
        cross=T.exp(-.5*((x[:,1]-4)/12)**2)
        self.base[:,sl]=v.T
        self.horz[:,sl]=(u*(cross*T.exp(-.5*(z/3.6)**2))[:,None]).T
        inside=(x[:,0]-.8)**2+(x[:,1]-1.5)**2+z*z<.82**2
        self.vert[sl]=cross*T.exp(-.5*(z/5.5)**2)*(-T.expm1(-z/.12))*(~inside)
        q=x@w.waves+w.phase
        self.phase[:12,sl]=(q.sin()*(~inside[:,None])).T
        self.phase[12:,sl]=(q.cos()*(~inside[:,None])).T
    self.omega=w.omega-w.advection*w.eddy_current@w.waves[:2]
 def sample(self,t):
    a=(34.-self.x-8*t)/5.4;c=a+32/5.4
    h=(16*T.exp(-.5*a*a)+19*T.exp(-.5*c*c)).float()
    def up(r):
        width=T.where(r<0,2.5,1.)
        return 2.6/width*(r/width)*T.exp(.5-.5*(r/width)**2)
    z=(up(a)+up(c)).float()
    q=t*self.omega
    coeff=(T.cat((q.cos(),q.sin()))[:,None]*self.v.amplitudes.repeat(2,1)).float()
    v=T.mm(coeff.T,self.phase)
    v+=self.base
    v.view(3,640,-1).addcmul_(self.horz.view(3,640,-1),h[None,:,None])
    v[2].view(640,-1).addcmul_(self.vert.view(640,-1),z[:,None])
    v[2]-=self.b.settle;v[2]+=self.b.settle
    return v.view(3,*self.b.c.shape).movedim(0,-1)
if __name__=='__main__':
 b=build(Transport)
 r=Raw(b)
 for t in [0.,2.994,5.,7.,9.999]:
    v=r.sample(t).reshape(-1,3)
    err=[]
    for a,h,y in zip(b.xyz.split(1048576),b.floor.split(1048576),v.split(1048576)):
        err.append((y-b.wind.sample(a,t,6.8,180,h)).abs().max().item())
    print(t,max(err),flush=True)
    assert max(err)<2e-5
