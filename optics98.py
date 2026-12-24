from pathlib import Path
import sys,subprocess,time
import numpy as np
import render97 as r
from PIL import Image
name=sys.argv[1]
h={'fine01':.25,'high01':.125}[name]
folder=Path('outputs/full98')/name
dest=r.folder('F98'+name)
(dest/'optical_depth').mkdir(parents=True)
(dest/'rgb').mkdir()
mat=r.projection(h)
with subprocess.Popen([str(Path.home()/'miniconda3/envs/mamba_ldcrf_env/bin/python'),'-Bu','sensor98.py',str(dest)],stdin=subprocess.PIPE) as s:
 for i in range(301):
    field=folder/f'{i:03}.npy'
    for _ in range(2400):
        if field.is_file():break
        time.sleep(.5)
    c=np.load(field,mmap_mode='r')
    tau=(mat@c.ravel()).reshape(r.depth.shape)
    assert np.isfinite(tau).all() and tau.min()>=0
    r.op.opacity=lambda *args:-np.expm1(-tau)
    pic,linear=r.op.composite(r.rgb,r.hdr.copy(),r.depth,[1],None)
    g=linear@np.array([.2126,.7152,.0722],'f')
    s.stdin.write(g.tobytes())
    np.save(dest/'optical_depth'/f'{i:06}.npy',tau)
    Image.fromarray(pic).save(dest/'rgb'/f'{i:06}.png',compress_level=1)
    if i%30==0:print(i,tau.mean(),tau.max(),g.min(),g.max(),flush=True)
 s.stdin.close()
 assert s.wait()==0
