from pathlib import Path
from src.lab import read_json
from src.terrain import MarsTerrain
from src.volume import DustVolume
from src.dynamics import ParticleDynamics
import numpy as np,time,csv,sys
root=Path('outputs/event97')
cfg=read_json('configs/volume92.json')
env=read_json('outputs/volume92/gust_front/environment_config.json')
terrain=MarsTerrain(Path(cfg['scene']).with_name('terrain.json'))
x,y,z=cfg['scene_anchor_world_m']
def ground(u,v):return terrain.elevation(u+x,v+y)-z
for tag in sys.argv[1:]:
 h={'ref':.5,'fine':.25,'coarse':1.}[tag]
 path=root/tag;path.mkdir(parents=True,exist_ok=True)
 dust=ParticleDynamics(env['dust'],env['dynamics'],42,ground)
 obj=DustVolume(dust,dict(cfg['volume'],cell=h))
 print(tag,obj.c.shape,flush=True)
 tic=time.time()
 with (path/'balance.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow('frame mass added lost residual div_rms seconds'.split())
    for i in range(301):
        obj.step(1/30 if i else 0,6.8,180,1)
        c=obj.c
        assert np.isfinite(c).all() and c.min()>=-1e-6
        if tag=='ref' and i%3==0:
            old=np.load(f'outputs/volume92/gust_front/volume/{i:06d}.npz')['extinction']
            if i%30==0:print('ref max err',i,np.max(abs(c-old)),flush=True)
        temp=path/'frame.npy';np.save(temp,c);temp.replace(path/f'{i:03d}.npy')
        m=float(c.sum(dtype=float)*h**3)
        w.writerow([i,m,obj.added,obj.lost,m+obj.lost-obj.added,obj.divergence_rms[-1],round(time.time()-tic,2)])
        f.flush()
        if i%30==0:print(tag,i,round(m,2),round(time.time()-tic,1),flush=True)
