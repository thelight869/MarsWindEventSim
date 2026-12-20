from density9 import *
from src.volume import DustVolume
from src.dynamics import ParticleDynamics
from src.terrain import MarsTerrain
c=json.load(open('configs/volume83.json'))
anchor=c['scene_anchor_world_m']
terrain=MarsTerrain(Path(c['scene']).with_name('terrain.json'))
def ground(x,y):return terrain.elevation(x+anchor[0],y+anchor[1])-anchor[2]
def domain(cfg,seed=42):return DustVolume(ParticleDynamics(c['dust'],c['dynamics'],seed,ground),cfg)
base=c['volume']
options={'base':base}
for key in ['tilt','ramp','onset']:
 for ratio in [.8,1.2]:options[key+str(ratio)]={**base,key:base[key]*ratio}
for k,delay,grad,peak,sigma,tail in [('C',-.85,-.12,1.35,.62,.32),('D',-1.05,-.25,1.1,.43,.36),('E',-.6,-.10,1.45,.68,.5)]:
 options[k]=dict(base,front_profile=dict(center=4,width=2,inner_delay=delay,outer_delay=.32,gradient=grad,peak=peak,sigma=sigma,tail=tail,amplitude=1.6))
def budget(options,seed=42):
 v=domain(base,seed)
 total={k:0. for k in options}
 for i in range(211):
  if v.time-v.last>=.09999:v.refresh(6.8,180)
  rate=(np.maximum(v.v.max((0,1,2)),0)-np.minimum(v.v.min((0,1,2)),0)).sum()/v.h+v.settle/v.h+6*v.diff/v.h**2
  dt=1/30 if i else 0
  n=max(1,int(np.ceil(rate*dt/.95)))
  u=np.maximum(-v.v[-1,:,:,0],0)*v.open[-1]
  for _ in range(n):
   for k,cfg in options.items():
    v.cfg=cfg
    total[k]+=float((u*v.supply(0,-1,1)).sum())*dt/n*v.h**2
   v.time+=dt/n
 return total
if __name__=='__main__':
 totals=budget(options)
 print(totals,flush=True)
 assert abs(totals['base']-668.521158)<.05
 for k,v in options.items():v['extinction']=.355*totals['base']/totals[k]
 (out/'options.json').write_text(json.dumps(options,indent=2))
