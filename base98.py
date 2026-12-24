from pathlib import Path
from src.lab import read_json
from src.terrain import MarsTerrain
from src.volume import DustVolume
from src.dynamics import ParticleDynamics
import numpy as np,time,csv
root=Path('outputs/full98')
cfg=read_json('configs/volume92.json')
env=read_json('outputs/volume92/gust_front/environment_config.json')
terrain=MarsTerrain(Path(cfg['scene']).with_name('terrain.json'))
x,y,z=cfg['scene_anchor_world_m']
def ground(u,v):return terrain.elevation(u+x,v+y)-z
def make(h,cls=DustVolume,steps=34):
 return cls(ParticleDynamics(env['dust'],env['dynamics'],42,ground),dict(cfg['volume'],cell=h,pressure_steps=steps))
if __name__=='__main__':
 for h in [.25,.5]:
    v=make(h);d=root/f'cpu{h}';d.mkdir()
    for i in range(7):
        t=time.perf_counter();v.step(1/30 if i else 0,6.8,180,1)
        print(h,i,time.perf_counter()-t,flush=True)
        np.save(d/f'{i}.npy',v.c)
