from mstorm_common import *
import v10common
d=Path('outputs/sparse01')
v=cv.VideoCapture(str(out/'MVP-Storm-center.mp4'))
e,t=stream(240);u,j=v10common.stream(240)
l=m=0
with open(d/'byframe.csv','w') as f:
 w=csv.writer(f);w.writerow('end_us,events,on,pixels,visible32,visible64,original'.split(','))
 for end in frames:
    ok,pic=v.read();assert ok
    h=t.searchsorted(end,'right');n=j.searchsorted(end,'right')
    z=e[l:h];x=z['x'].astype(int);y=z['y'].astype(int)
    mx=pic[40:400,640:][y,x].max(1)
    w.writerow([end,h-l,(z['p']==1).sum(),len(np.unique(y*640+x)),(mx>=48).sum(),(mx>=80).sum(),n-m]);l=h;m=n
assert not v.read()[0] and l==len(e)
b=np.genfromtxt(d/'byframe.csv',names=True,delimiter=',')
for k in b.dtype.names[1:]:print(k,b[k].sum(),np.median(b[k]),np.sort(b[k])[-120:].sum()/b[k].sum())
