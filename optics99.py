from pathlib import Path
import sys,subprocess,time,csv
import numpy as np
import render97 as r
from PIL import Image
run=sys.argv[1]
names=sys.argv[2:] or ['P','S']
base=Path('outputs/full99')/run
mat=r.projection(.125)
workers={};folders={}
for tag in names:
    dest=r.folder('F99'+run+tag)
    assert not (dest/'IEBCS.npz').exists()
    (dest/'optical_depth').mkdir(parents=True,exist_ok=True)
    (dest/'rgb').mkdir(exist_ok=True)
    folders[tag]=dest
    workers[tag]=subprocess.Popen([str(Path.home()/'miniconda3/envs/mamba_ldcrf_env/bin/python'),'-Bu','sensor98.py',str(dest)],stdin=subprocess.PIPE)
with (base/('observer-'+''.join(names)+'.csv')).open('w') as f:
 w=csv.writer(f);w.writerow('frame,tag,center,sky,inventory_above_3m,inventory_aloft_middle,inventory_aloft_north,inventory_aloft_upwind,inventory_aloft_downwind'.split(','))
 for i in range(301):
    for tag in names:
        dest=folders[tag]
        field=base/tag/f'{i:03}.npy'
        for _ in range(1800):
            if field.is_file():break
            time.sleep(.5)
        c=np.load(field,mmap_mode='r')
        tp=dest/'optical_depth'/f'{i:06}.npy';rp=dest/'rgb'/f'{i:06}.png'
        tau=np.load(tp) if tp.exists() else (mat@c.ravel()).reshape(r.depth.shape)
        assert np.isfinite(tau).all() and tau.min()>=0
        alpha=-np.expm1(-tau);r.op.opacity=lambda *args:alpha
        pic,linear=r.op.composite(r.rgb,r.hdr.copy(),r.depth,[1],None)
        g=linear@np.array([.2126,.7152,.0722],'f')
        workers[tag].stdin.write(g.tobytes())
        if not tp.exists():np.save(tp,tau)
        if rp.exists():assert np.array_equal(np.asarray(Image.open(rp)),pic)
        else:Image.fromarray(pic).save(rp,compress_level=1)
        col=c[:,:,40:].sum(axis=2,dtype=float)*.125**3
        row=[i,tag,alpha[25:105,256:384].mean(),alpha[r.op.sky_mask].mean(),col.sum(),col[240:400].sum(),col[:,240:].sum(),col[400:].sum(),col[:240].sum()]
        w.writerow(row);f.flush()
        if i%15==0:print(row,flush=True)
for proc in workers.values():proc.stdin.close()
for proc in workers.values():assert proc.wait()==0
