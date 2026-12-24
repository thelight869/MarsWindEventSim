from gpu98 import *
import gpu98,mg99
def build(cls=Full):
 def floor125(u,w):
    if u.size==640*320*96:return np.repeat(ground(u[::96],w[::96]),96)
    return ground(u,w)
 return cls(ParticleDynamics(env['dust'],env['dynamics'],42,floor125),dict(cfg['volume'],cell=.125))
if __name__=='__main__':
 v=build()
 solver=mg99.Solver(v.open,.125);gpu98.project=solver
 for i in (30,150,270):
    ck=T.load(root/'high01'/f'chk{i:03}.pt',map_location='cuda')
    v.time=ck['time'];v.pressure=ck['pressure']
    start=time.perf_counter();v.refresh(6.8,180);T.cuda.synchronize()
    print(i+1,v.div.tolist(),time.perf_counter()-start,solver.hist,flush=True)
