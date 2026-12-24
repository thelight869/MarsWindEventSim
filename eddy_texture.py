import numpy as np
from pathlib import Path
for d in [Path('outputs')/p/'240' for p in ('light02','sgs01','sgs02')]:
 for name,ids,roi in [('gust',range(82,100),np.s_[:,240:,:]),('dense',range(205,220),np.s_[:,25:105,256:384])]:
    out=[]
    for i in ids:
        v=np.load(d/f'{i:03}.npy',mmap_mode='r')[:,0][roi][::16].copy()
        out.extend(np.mean(abs(np.diff(v,2,axis=2)),axis=(1,2))/np.mean(v,axis=(1,2)))
    print(d,name,'tau horiz second diff',np.mean(out))
