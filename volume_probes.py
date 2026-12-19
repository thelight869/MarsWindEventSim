"""Seed sensitivity of volume-only transport in a flat test domain."""
import json
from pathlib import Path
import numpy as np
from src.volume import DustVolume
from src.dynamics import ParticleDynamics

c=json.load(open('configs/volume82.json'))
for seed in [42,17,83]:
    dust=ParticleDynamics(c['dust'],c['dynamics'],seed)
    v=DustVolume(dust,dict(c['volume'],cell=.4))
    x,y,z=v.xyz.T
    probes=[np.flatnonzero((abs(x-x0)<.55)&(abs(y-2)<.6)&(abs(z-1.5)<.5)) for x0 in [6,0,-6]]
    history=[]
    for n in range(141):
        if n:v.step(.05,6.8,180,1.)
        row=[n*.05]+[v.c.ravel()[ids].mean() for ids in probes]
        history.append(row)
    a=np.array(history)
    times=[a[np.flatnonzero(a[:,i]>.05)[0],0] for i in (1,2,3)]
    print(seed,times,v.c.min(),flush=True)
    assert np.all(np.diff(times)>0) and v.c.min()>=0
    np.savetxt(f'outputs/volume8-tests/probe-{seed}.csv',a,delimiter=',',header='s,x6,x0,x-6',comments='')
