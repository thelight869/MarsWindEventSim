from analyze96 import op,rgb,hdr,depth,np,Path
from src.events import EVENT_DTYPE
import csv
d=Path('outputs/volumeF99pair01S/gust_front')
e=np.load(d/'IEBCS.npz')
x,y,t=[e[k] for k in 'xyt'];roi=np.s_[25:105,256:384]
with open('outputs/hf01/archive.csv','w') as f:
 w=csv.writer(f);w.writerow('frame,us,opacity,opaque99,center,meanLogDelta,above24,centerDelta,events,centerEvents,active,peakThousandth'.split(','))
 for i in range(301):
    tau=np.load(d/'optical_depth'/f'{i:06}.npy')
    a=-np.expm1(-tau);op.opacity=lambda *args:a
    _,lin=op.composite(rgb,hdr.copy(),depth,[1],None)
    l=np.log1p((lin@np.array([.2126,.7152,.0722],'f')).astype(float)*1e4)
    if i:
        u=round(i*1e6/30);v=round((i-1)*1e6/30)
        p,q=t.searchsorted([v,u],side='right')
        X=x[p:q];Y=y[p:q];dl=abs(l-last)
        r=[i,u,a.mean(),(a>.99).mean(),a[roi].mean(),dl.mean(),(dl>=.24).mean(),dl[roi].mean(),q-p,((X>=256)&(X<384)&(Y>=25)&(Y<105)).sum(),len(np.unique(X.astype(int)+640*Y.astype(int))),((t[p:q]-v)<=1000).sum()]
        w.writerow(r)
        if i in (90,180,195,204,210,213,216,219,225,240):print(*r)
    last=l
