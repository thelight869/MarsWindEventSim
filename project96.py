from regional_replay92 import *
from src.volume import DustVolume
import inspect,textwrap,time
out=Path('outputs/event96');out.mkdir(exist_ok=True)
base=folder('92')
bg=np.load(base/'background.npz')
cam=json.load(open(base/'camera_config.json',encoding='utf-8-sig'))
op=AerosolOptics(cam,cam['aerosol']);op.set_view(bg['eye'],bg['basis'])
depth=bg['depth']
source=textwrap.dedent(inspect.getsource(DustVolume.integrate))
assert source.count('dz = self.h/(2*norm.max())')==1
for name,stride,factor in [('base',2,1),('fineZ',2,2),('fineXY',1,1),('fineBoth',1,2)]:
    tic=time.time()
    path=out/name;path.mkdir(exist_ok=True)
    env={'np':np}
    exec(source.replace('dz = self.h/(2*norm.max())',f'dz = self.h/({2*factor}*norm.max())'),env)
    obj=DustVolume.__new__(DustVolume)
    obj.fold=0;obj.ray_cache=None;obj.cfg={'stride':stride}
    for i in range(0,301,3):
        with np.load(base/'volume'/f'{i:06d}.npz') as rec:
            obj.c=rec['extinction'];obj.h=float(rec['cell']);obj.lo=rec['lower']
        tau=env['integrate'](obj,op,depth)
        assert np.isfinite(tau).all() and tau.min()>=0
        if i==0 and factor==1:assert np.array_equal(tau,DustVolume.integrate(obj,op,depth))
        np.save(path/f'{i:03d}.npy',tau)
        if i%60==0:print(name,i,obj.ray_cache[-1],round(time.time()-tic,1),flush=True)
    del obj
