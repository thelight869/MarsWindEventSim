from pathlib import Path
import numpy as np
import csv,sys
w=csv.writer(sys.stdout)
w.writerow(['frame','max_abs','bad_voxels'])
failed=0
for i in range(0,301,3):
    a=np.load(f'outputs/event97/ref/{i:03d}.npy')
    with np.load(f'outputs/volume92/gust_front/volume/{i:06d}.npz') as z:
        b=z['extinction']
    if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError(i)
    bad=int((~np.isclose(a,b,rtol=1e-5,atol=1e-6)).sum())
    w.writerow([i,np.max(abs(a-b)),bad])
    failed+=bad
sys.exit(int(failed>0))
