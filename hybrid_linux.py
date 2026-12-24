from pathlib import Path
import numpy as np, torch,time,csv
from src.lab import read_json
from src.terrain import MarsTerrain
from src.dynamics import ParticleDynamics
from src.volume import DustVolume
from gpu_wind import DeviceWind
from projection_probe import project
class Hybrid(DustVolume):
    def __init__(self,dust,cfg):
        super().__init__(dust,cfg)
        self.cuda_wind=DeviceWind(self.field)
        self.points,self.ground,self.mask,self.pgpu,self.bpoints,self.bfloor=[torch.as_tensor(a,device='cuda:0') for a in (self.xyz,self.floor,self.open,self.pressure,self.probes,self.surface.ravel())]
    def refresh(self,speed,angle):
        v=self.cuda_wind.sample(self.points,self.time,speed,angle,self.ground)
        v[:,2]-=self.settle
        air=v.reshape(self.c.shape+(3,)).float()
        air[...,2]+=self.settle
        faces,self.pgpu,before,after=project(air,self.mask,self.pgpu,self.pressure_steps)
        self.divergence_rms=tuple(float(torch.sqrt((x[self.mask]**2).mean())/self.h) for x in (before,after))
        self.v=np.empty(self.c.shape+(3,),'f')
        faces=[f.cpu().numpy() for f in faces]
        self.faces = []
        self.boundary = []
        self.face_rate = 0.
        for j,field in enumerate(faces):
            u = np.moveaxis(field,j,0)
            if j==2:
                ok=np.moveaxis(self.open,j,0)
                u[1:-1]-=self.settle*(ok[1:]&ok[:-1])
                u[0]-=self.settle*ok[0]
                u[-1]-=self.settle*ok[-1]
            np.moveaxis(self.v[...,j],j,0)[:]=.5*(u[:-1]+u[1:])
            self.face_rate+=max(u.max(),0)-min(u.min(),0)
            self.boundary.append((u[0],u[-1]))
            self.faces.append((np.maximum(u[1:-1],0),np.minimum(u[1:-1],0)))
        if self.bed_source:
            ref=self.cuda_wind.sample(self.bpoints,self.time,speed,angle,self.bfloor).cpu().numpy()
            self.ref_speed=np.linalg.norm(ref[:,:2],axis=1).reshape(self.bed.shape)
            self.excess=np.maximum((self.ref_speed/self.critical)**2-1.,0.)
        self.last,self.controls=self.time,(speed,angle)

if __name__=='__main__':
    cfg=read_json('configs/volume92.json')
    env=read_json('outputs/volume92/gust_front/environment_config.json')
    terrain=MarsTerrain(Path(cfg['scene']).with_name('terrain.json'))
    x,y,z=cfg['scene_anchor_world_m']
    def ground(u,v):return terrain.elevation(u+x,v+y)-z
    v=Hybrid(ParticleDynamics(env['dust'],env['dynamics'],42,ground),cfg['volume'])
    for t in [0.,3.5,7.,10.]:
        a=v.field.sample(v.xyz,t,6.8,180,v.floor)
        b=v.cuda_wind.sample(v.points,t,6.8,180,v.ground).cpu().numpy()
        print('wind',t,abs(a-b).max())
        np.testing.assert_allclose(a,b,rtol=1e-5,atol=1e-6)
    dst=Path('outputs/gpu-hybrid-01');dst.mkdir()
    torch.cuda.reset_peak_memory_stats()
    with (dst/'comparison.csv').open('x') as f:
        w=csv.writer(f);w.writerow('frame,max_abs,bad,minimum,mass,added,lost,div,step_seconds'.split(','))
        for i in range(301):
            start=time.perf_counter()
            v.step(1/30 if i else 0,6.8,180,1)
            torch.cuda.synchronize()
            sec=time.perf_counter()-start
            a=np.load(f'outputs/event97/ref/{i:03}.npy')
            assert np.isfinite(v.c).all() and v.c.min()>=0
            err=abs(v.c-a).max()
            bad=int((~np.isclose(v.c,a,rtol=1e-5,atol=1e-6)).sum())
            w.writerow([i,err,bad,v.c.min(),v.c.sum(dtype=float)*.125,v.added,v.lost,v.divergence_rms[-1],sec])
            f.flush()
            if i%30==0:print(i,err,bad,torch.cuda.max_memory_allocated()/2**20)
