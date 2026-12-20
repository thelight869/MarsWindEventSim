from pathlib import Path
import csv,time
import numpy as np
from src.terrain import MarsTerrain
from src.dynamics import ParticleDynamics
from src.volume import DustVolume
from src.lab import read_json
cfg=read_json('configs/volume92.json')
env=read_json('outputs/volume92/gust_front/environment_config.json')
terrain=MarsTerrain(Path(cfg['scene']).with_name('terrain.json'))
x,y,z=cfg['scene_anchor_world_m']
def ground(u,v):return terrain.elevation(u+x,v+y)-z
root=Path('outputs/event97')
rows=[]
for tag,h in [('coarse',1.),('ref',.5),('fine',.25)]:
 v=DustVolume(ParticleDynamics(env['dust'],env['dynamics'],42,ground),dict(cfg['volume'],cell=h))
 assert np.allclose(v.lo,[-40,-10,-2]) and np.allclose(v.lo+h*np.array(v.c.shape),[40,30,10])
 assert np.load(root/tag/'000.npy').shape==v.c.shape
 rows.append([tag,h,v.open.sum()*h**3,v.erodible.sum()*h**2])
 del v
print(rows,flush=True)
for _ in range(5000):
 if (root/'fine'/'300.npy').is_file():break
 time.sleep(2)
for row in rows:
 s=np.genfromtxt(root/row[0]/'balance.csv',names=True,delimiter=',')
 assert np.array_equal(s['frame'],np.arange(301))
 rel=np.abs(s['residual'])/np.maximum(s['added'],1e-12)
 assert np.max(rel)<.01
 row.extend([rel.max(),np.median(s['div_rms']),s['added'][-1],s['mass'][-1],s['seconds'][-1]])
with (root/'budget.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow('group cell open_m3 erodible_m2 max_rel_residual median_div added final_mass seconds'.split());w.writerows(rows)
with (root/'common.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow('frame coarse_to_ref_l1 ref_to_fine_l1 fine_subcell_l1'.split())
 for i in range(301):
    a,b,c=[np.load(root/tag/f'{i:03d}.npy') for tag in ('coarse','ref','fine')]
    def avg(a):
        x,y,z=np.array(a.shape)//2
        return a.reshape(x,2,y,2,z,2).mean(axis=(1,3,5))
    def l1(u,v):return abs(u-v).sum(dtype=float)/max(1.e-10,abs(v).sum(dtype=float))
    q=avg(c)
    w.writerow([i,l1(a,avg(b)),l1(avg(b),avg(q)),l1(q[:,None,:,None,:,None],c.reshape(160,2,80,2,24,2))])
print('validated',flush=True)
