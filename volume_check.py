"""Independent uniform-wind transport and optical continuity checks."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
from src.volume import DustVolume
from src.dynamics import ParticleDynamics
out = Path('outputs/volume8-tests')
out.mkdir(exist_ok=True,parents=True)
def stats(t):
    mask = t>.15
    return mask.mean(),t.mean(),t.std()
def trial(h,seed):
    d=ParticleDynamics({},dict(field=dict(obstacles=[dict(center_xy_m=[0,1], radius_m=.6)])),seed)
    v=DustVolume(d,dict(lo=[-4,-2,0],hi=[4,5,3],cell=h,stride=2,
        tilt=.14,onset=-.82,ramp=.55,duration=2.65))
    cam=SimpleNamespace(eye=np.array([0.,-2.,1.]),basis=np.array([[1.,0,0],[0,0,1],[0,1,0]]),tan_half_fov=1)
    depth=np.full((90,160),np.inf)
    rows=[]
    for i in range(121):
        if i:
            v.step(1/30,4,180,1)
        assert v.c.min()>=0 and not v.c[~v.open].any()
        mass=v.c.sum(dtype=float)*h**3
        err=abs(mass-v.added+v.lost)/max(v.added,1.e-10)
        tau=v.integrate(cam,depth)
        rows.append([i/30,*stats(tau),mass,v.added,v.lost,err])
        if i%15==0:
            Image.fromarray((255*(-np.expm1(-tau))).astype('uint8')).save(out/f'tau-{h}-{i}.png')
    a=np.array(rows)
    np.savetxt(out/f'grid-{h}.csv',a,delimiter=',',header='time,coverage_above_tau_015,mean_tau,std_tau,inventory,in,out,error',comments='')
    print(h,a[:,7].max(),a[::15,1].round(3),flush=True)
    return a
if __name__=='__main__':
    x,y=[trial(h,42) for h in [.2,.1]]
    print('absolute coverage differences median/max',np.percentile(abs(x[:,1]-y[:,1]),[50,100]))
