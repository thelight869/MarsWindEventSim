"""0.125 m independent matched pair. No camera, rays or image metrics here."""
from test99 import *
import flux99,copy,json,sys,os
import torch.nn.functional as F
class Transport(Full):
 def advance(self,fac,axis,end,closed):
    flux99.advance(self,fac,axis,end,closed)
    if self.external and not closed:
        for j,e,src in self.extra:
            self.c.select(j,e).add_(fac*src)
        self.budget[0]+=self.extra_rate*(fac*self.h**3)
 def refresh(self,*args):
    super().refresh(*args)
    flux99.prepare(self)
 def environment(self,x):
    # External air mass in advecting material coordinates. Only evaluated at
    # t=0 and on incoming characteristics of the six physical boundary faces.
    u,y,z=x.float().unbind(-1)
    xi=u+(6.8+1.2*((z-1)/3).clamp(0,1)+.35*T.sin(y*.34))*self.time
    a=((xi-23.-.18*(10-y))/15).clamp(0,1)
    gate=a*a*(3-2*a)
    g=T.stack([(z+2)/6-1,(y+10)/20-1,(xi+40)/90-1],-1)
    q=g.reshape(1,-1,1,1,3)
    eta=0.
    for cloud,k in zip(self.clouds,(.82,.58)):
        eta=eta+k*F.grid_sample(cloud,q,align_corners=True,padding_mode='border').view_as(z)
    return .075*gate*T.exp(-z.clamp_min(0)/14)*T.exp((eta-.16).clamp(-1.7,1.45))
 def init_exterior(self):
    gen=T.Generator(device='cuda').manual_seed(42)
    self.clouds=[T.randn((1,1,*s),device='cuda',generator=gen) for s in [(29,18,9),(89,51,21)]]
    for c,p in zip(self.c.view(-1).split(1048576),self.xyz.split(1048576)):c.copy_(self.environment(p))
    self.c*=self.open
    self.initial=self.c.sum(dtype=T.double).item()*self.h**3
 def boundaries(self):
    self.extra=[];self.extra_rate=0.
    for j in range(3):
        for e,sg in ((0,1),(-1,-1)):
            x=self.xyz.view(*self.c.shape,3).select(j,e).clone()
            x[...,j]-=sg*self.h*.5
            src=self.environment(x)*(sg*self.boundary[j][e]).clamp_min(0)
            self.extra.append((j,e,src))
            self.extra_rate=self.extra_rate+src.sum(dtype=T.double)
def run():
    d=Path('outputs/full99')/sys.argv[1]
    resume='--resume' in sys.argv
    d.mkdir(exist_ok=resume)
    v=build(Transport);v.external=False;v.initial=0.
    solver=mg99.Solver(v.open,.125);gpu98.project=solver
    b=copy.copy(v);b.external=True
    for k in ('c','bed','active','activity','budget'):setattr(b,k,getattr(v,k).clone())
    b.loads={};b.init_exterior()
    group={'P':v,'S':b}
    keys=['time','c','bed','active','activity','budget','loads']
    config=dict(base=v.cfg,solver='mg99',eps=solver.eps,extinction_scale=.075,front=[23,38],seed=42,h=.125,dt=1/30,frames=301)
    start=0
    if resume:
        ck=T.load(d/'checkpoint.pt',map_location='cuda')
        assert ck['config']==config
        start=ck['frame']+1
        v.pressure=ck['pressure']
        for tag,w in group.items():
            for k in keys:setattr(w,k,ck[tag][k])
        del ck
    else:
        (d/'config.json').write_text(json.dumps(config,indent=2))
        for tag in group:(d/tag).mkdir()
    print('start',start,'external initial',b.initial)
    with (d/f'run{start}.csv').open('x') as f:
        out=csv.writer(f)
        out.writerow('frame,tag,pre,post,cycles,n,min,max,inventory,initial,added,lost,bed,rel,external_in,step_s,elapsed_s,peak_MiB'.split(','))
        t0=time.perf_counter()
        for i in range(start,301):
            dt=1/30 if i else 0
            T.cuda.synchronize();t=time.perf_counter()
            v.step(dt,6.8,180,1)
            for key in ('faces','boundary','face_rate','ratio','controls','last','U','fluxes','dep_idx'):setattr(b,key,getattr(v,key))
            b.boundaries()
            b.step(dt,6.8,180,1)
            T.cuda.synchronize();sec=time.perf_counter()-t
            assert b.time==v.time and v.last_n==b.last_n
            pre,post=v.div.tolist()
            assert post<=.001 and post<=.001*pre
            for tag,w in group.items():
                c=w.c.cpu().numpy();m=c.sum(dtype=float)*w.h**3
                added,lost,bed=w.budget.tolist()
                rel=abs(m+lost-added-w.initial)/max(w.initial+added,1e-12)
                assert np.isfinite(c).all() and c.min()>=0 and rel<.01,(tag,i,rel,c.min())
                p=d/tag/f'{i:03d}.npy'
                if p.exists():assert np.array_equal(np.load(p),c)
                else:
                    np.save(d/tag/'work.npy',c);(d/tag/'work.npy').replace(p)
                row=[i,tag,pre,post,len(solver.hist)-1,w.last_n,c.min(),c.max(),m,w.initial,added,lost,bed,rel,added-v.budget[0].item(),sec,time.perf_counter()-t0,T.cuda.max_memory_allocated()/2**20]
                out.writerow(row);f.flush()
                if i%10==0:print(*row,flush=True)
            if i%15==0:
                ck={tag:{k:getattr(w,k) for k in keys} for tag,w in group.items()}
                ck.update(pressure=v.pressure,frame=i,config=config)
                T.save(ck,d/'temp.pt');(d/'temp.pt').replace(d/'checkpoint.pt');del ck
if __name__=='__main__':run()
