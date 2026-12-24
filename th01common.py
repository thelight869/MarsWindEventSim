from mstorm_view import *
from hfStats import cc
root=Path('outputs/th01');codes=[24,20,15,10,5]
def clock(slow):
 ends=np.arange(2000,10000001,2000) if slow else frames
 starts=np.r_[0,ends[:-1]]
 return starts,ends,np.rint((ends+starts)*.5*1920/1e6).astype(int)
def get(code):
 path=root/str(code)/'events.npz' if code!=24 else folder(240)/'denseIEBCS1920.npz'
 with np.load(path) as z:
    e=np.empty(len(z['t']),EVENT_DTYPE)
    for k in 'xytp':e[k]=z[k]
 t=e['t'].copy();assert np.all(np.diff(t)>=0) and t.min()>0 and t.max()<=1e7
 return e,t
m=np.load('outputs/mvp01/surface.npz')['material']
y,x=np.mgrid[:360,:640];rock=m==2
ring=(cv.distanceTransform((~rock).astype('uint8'),cv.DIST_L2,cv.DIST_MASK_PRECISE)<=15)&(~rock)
regions={'all':x>=0,'near':y>=240,'gravel':(y>=240)&(m==3),'rock':rock,'ring':ring,'central':(x>=256)&(x<384)&(y>=25)&(y<105)}
periods={'all':(0,10000000),'gust':(2700000,3300000),'dense':(6800000,7300000),'7s':(6966667,7000000),'quiet':(9000000,10000000)}
for j,(lo,hi) in enumerate(zip([0,93,130,160,189,199,269],[93,130,160,189,199,269,300])):
 periods[str(j+1)]=(round(lo*1e6/30),round(hi*1e6/30))
if __name__=='__main__':
 d=root/'rgb';d.mkdir(exist_ok=True)
 for k in range(100):
    p=d/f'{k}.npy'
    if p.exists():continue
    ids=np.r_[clock(False)[2][k*12:k*12+12],clock(True)[2][k*50:k*50+50]]
    order=np.argsort(ids)
    arr=np.empty((62,360,640,3),'u1')
    for j in order:arr[j]=photo(240,ids[j])
    np.save(d/'temp.npy',arr);(d/'temp.npy').replace(p)
    if k%10==9:print(k,flush=True)
