"""Fixed-view MVP regional pilot; no changes to existing scene presets."""
from pathlib import Path
from itertools import product
import json
import numpy as np
from src.inlet import plane,plan_inlet
from src.terrain import MarsTerrain
from src.volume import DustVolume
from src.dynamics import ParticleDynamics
out=Path('outputs/region90')
def margins(c):
    v=c['volume']
    points=np.array(list(product(*zip(v['lo'],v['hi']))))
    clear=[]
    for s in (-1,1):
        eye,n=plane(c['camera'],s)
        p=points[points[:,0]==(v['lo'][0] if s<0 else v['hi'][0])].copy().astype(float)
        p[:,0]-=s*v['cell']
        clear.append(float(np.min((p-eye)@n)/np.linalg.norm(n)))
    return clear
def regional():
    c=json.loads(Path('configs/volume89.json').read_text())
    v=c['volume']
    # Explicit world bounds. Do not move them with the view.
    v.update(lo=[-40,-10,-2],hi=[40,30,10],cell=.5,tilt=.05)
    c['dynamics']['domain_m']=[-40,40,-10,30]
    # Keep the parcel bed out of view across the full transverse extent.
    c['dust']['origin'][1]=10.
    c['dust']['spread'][1]=20.
    c=plan_inlet(c,[180])
    assert min(margins(c))>=1
    return c
def run():
    c=regional()
    out.mkdir(exist_ok=True,parents=True)
    (out/'pilot.json').write_text(json.dumps(c,indent=2))
    a=c['scene_anchor_world_m']
    terrain=MarsTerrain(Path(c['scene']).with_name('terrain.json'))
    def floor(x,y):return terrain.elevation(x+a[0],y+a[1])-a[2]
    dust=ParticleDynamics(c['dust'],c['dynamics'],42,floor)
    v=DustVolume(dust,c['volume'])
    print('bounds',margins(c),v.c.shape,flush=True)
    data=[];maps=[]
    x,y,z=v.xyz.T.reshape(3,*v.c.shape)
    bins=x[:,:,0]
    for i in range(301):
        v.step(1/30 if i else 0,6.8,180,1)
        if i%3:continue
        mass=v.c.sum(dtype=float)*v.h**3
        residual=abs(mass-v.added+v.lost)/max(v.added,1e-8)
        assert residual<.01 and v.c.min()>=0
        column=v.c.sum(2)*v.h
        maps.append(column)
        data.append([i/30,mass,residual,(column>.1).mean(),column[bins<-10].sum()*v.h**2,
                     *[column[(bins>=b)&(bins<b+1)].mean() for b in (32,20,10,0,-10,-20,-30)]])
        if i%60==0:print(i,data[-1],flush=True)
    np.savetxt(out/'regional.csv',data,delimiter=',',header='seconds,inventory,balance_error,footprint,west_inventory,x32,x20,x10,x0,xm10,xm20,xm30',comments='')
    np.save(out/'columns.npy',np.array(maps))
if __name__=='__main__':run()
