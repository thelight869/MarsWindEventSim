"""Compare iteration counts from identical warm starts. Never modifies checkpoints."""
from gpu98 import *
d=root/'high01'
def floor125(u,w):
    # Grid z varies fastest and elevation depends only on x,y.
    if u.size==640*320*96:return np.repeat(ground(u[::96],w[::96]),96)
    return ground(u,w)
v=Full(ParticleDynamics(env['dust'],env['dynamics'],42,floor125),dict(cfg['volume'],cell=.125))
with (d/'pressure_scan02.csv').open('x') as f:
 w=csv.writer(f)
 w.writerow('frame,iterations,pre,post,sec,peak_MiB'.split(','))
 for i in (30,150,270):
    ck=T.load(d/f'chk{i:03}.pt',map_location='cuda')
    assert ck['frame']==i and ck['config']==v.cfg
    v.time=ck['time']
    for n in (34,68,136,272):
        v.pressure_steps=n;v.pressure=ck['pressure'].clone()
        T.cuda.synchronize();t=time.perf_counter()
        v.refresh(6.8,180)
        T.cuda.synchronize();sec=time.perf_counter()-t
        row=[i+1,n,*v.div.tolist(),sec,T.cuda.max_memory_allocated()/2**20]
        if n==34:
            a=np.genfromtxt(d/'run.csv',names=True,delimiter=',')
            assert np.isclose(a['div_after'][i+1],row[3],rtol=1.e-5,atol=1.e-6)
        w.writerow(row);f.flush();print(row,flush=True)
