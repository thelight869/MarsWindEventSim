from pathlib import Path
import sys,time,csv,numpy as np
from world98 import motion
base=Path('outputs/full99/pair01')
for k in sys.argv[1:]:
 src=Path('outputs/full98/high01') if k=='old' else base/k
 dest=base/('cuts-'+k);dest.mkdir(exist_ok=True)
 with (dest/'motion.csv').open('w') as f,(dest/'mass.csv').open('w') as g:
    w=csv.writer(f);w.writerow('frame,x,y,dx,dy,r'.split(','))
    wt=csv.writer(g);wt.writerow('frame,above3m,mid3m,far3m'.split(','))
    for i in range(301):
        p=src/f'{i:03d}.npy'
        for j in range(2400):
            if p.exists():break
            time.sleep(.5)
        q=dest/f'{i:03d}.npz'
        if not q.exists():
            a=np.load(p)
            col=a[:,:,40:].sum(axis=2,dtype=float)*.125**3
            np.savez(dest/'tmp.npz',top=a[:,:,27].T[::-1],side=a[:,122,:].T[::-1],upper=a[:,:,55].T[::-1],mass=[col.sum(),col[240:400].sum(),col[:,240:].sum()])
            (dest/'tmp.npz').replace(q)
            del a
        with np.load(q) as z:
            u=z['top'].copy();wt.writerow([i,*z['mass']])
        if i%3==0:
            if i:
                for row in motion(last,u):w.writerow([i,*row])
            last=u
        if i%30==0:print(k,i,flush=True);f.flush();g.flush()
