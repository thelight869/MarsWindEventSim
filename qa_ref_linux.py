"""Independent ref-only audit using qa97.py definitions."""
from pathlib import Path
import json,numpy as np,csv
from src.terrain import MarsTerrain
from src.dynamics import ParticleDynamics
from src.volume import DustVolume
from src.lab import read_json
cfg=read_json('configs/volume92.json')
env=read_json('outputs/volume92/gust_front/environment_config.json')
terrain=MarsTerrain(Path(cfg['scene']).with_name('terrain.json'))
x,y,z=cfg['scene_anchor_world_m']
def ground(u,v):return terrain.elevation(u+x,v+y)-z
v=DustVolume(ParticleDynamics(env['dust'],env['dynamics'],42,ground),dict(cfg['volume'],cell=.5))
assert np.allclose(v.lo,[-40,-10,-2]) and np.allclose(v.lo+.5*np.array(v.c.shape),[40,30,10])
ref=Path('outputs/event97/ref')
s=np.genfromtxt(ref/'balance.csv',names=True,delimiter=',')
assert np.array_equal(s['frame'],np.arange(301))
rel=np.abs(s['residual'])/np.maximum(s['added'],1e-12)
stats=dict(open_m3=float(v.open.sum()*.125),erodible_m2=float(v.erodible.sum()*.25),max_rel_residual=float(rel.max()),median_div=float(np.median(s['div_rms'])),added=float(s['added'][-1]),final_mass=float(s['mass'][-1]),seconds=float(s['seconds'][-1]))
old=next(r for r in csv.DictReader(open('docs/storm-reference/results97/budget.csv')) if r['group']=='ref')
print(json.dumps({'linux':stats,'windows':old},indent=2),flush=True)
assert rel.max()<.01
assert stats['open_m3']==float(old['open_m3']) and stats['erodible_m2']==float(old['erodible_m2'])
low=high=total=exact=bad=0
for i in range(301):
 a=np.load(ref/f'{i:03d}.npy')
 assert a.shape==v.c.shape and np.isfinite(a).all()
 low=min(low,float(a.min()))
 assert np.isclose(a.sum(dtype=float)*.125,s['mass'][i],atol=1e-10,rtol=1e-12)
 if i%3:continue
 with np.load(f'outputs/volume92/gust_front/volume/{i:06d}.npz') as zfile:b=zfile['extinction']
 assert b.shape==a.shape and np.isfinite(b).all()
 high=max(high,float(np.max(abs(a-b))))
 exact+=int(np.array_equal(a,b))
 total+=a.size
 bad+=int(np.count_nonzero(abs(a.astype(float)-b)>1e-6+1e-5*abs(b.astype(float))))
print(dict(minimum=low,max_abs=high,exact_frames=exact,voxels=total,bad=bad))
assert low>=0 and bad==0
