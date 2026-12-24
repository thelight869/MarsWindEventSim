"""Local optical extinction, m^-1. No mass calibration."""
import numpy as np
from itertools import product
class DustProbe:
 def __init__(self,point,shape=(640,320,96),step=(.125,.125,.125)):
    q=(np.array(point)-[-39.9375,-9.9375,-1.9375])/step
    a=np.floor(q).astype(int)
    if (a<0).any() or (a+1>=shape).any():raise ValueError('outside sample region')
    self.nodes=[(tuple(a+i),np.prod(np.where(i,q-a,1-q+a))) for i in product((0,1),repeat=3)]
 def sample(self,extinction):
    return sum(extinction[i]*v for i,v in self.nodes)
if __name__=='__main__':
 from probe_points import locations
 probes=[DustProbe(p,(640,40,96),(.125,1,.125)) for p in locations]
 samples=[]
 for i in range(15,601,15):
    c=np.load(f'outputs/far01/slice{i}.npy',mmap_mode='r')
    samples.append([i/30,*[p.sample(c) for p in probes]])
 z=np.array(samples)
 assert np.isfinite(z).all() and z.min()>=0
 print(z[::4]);print(z.max(0))
 np.savetxt('../../outputs/PairWind-dust.csv',z,delimiter=',',header='time_s,near_extinction_per_m,far_extinction_per_m',comments='',fmt='%.10g')
