"""Image-only metrics for the additional offline RGB/EVIS pass."""
import response92 as movie
from report87 import *
from local92 import local,longest
movie.k='92r'
movie.base=folder('92r').parent
def evaluate():
    d=folder('92r')
    data=np.genfromtxt(d/'replay.csv',names=True,delimiter=',')
    assert len(data)==301
    movie.movie('92')
    local('92r')
    from regional90 import out as dest
    a=np.genfromtxt(dest/'local92r.csv',names=True,delimiter=',')
    from audit86 import audit,check
    q=audit(d)
    for ch,values in enumerate(([.02,.04,.08],[2,4,8])):
        for t in values:print('entry',ch,t,check(q,ch,t))
    for name in ('91response','92','92r'):
        d=folder(name)
        loc=np.genfromtxt(dest/f'local{name}.csv',names=True,delimiter=',')
        if name!='92r':
            sky=np.genfromtxt(d/'dynamics_samples.csv',names=True,delimiter=',')['sky_mean_opacity']
        else:sky=data['sky_mean_opacity']
        cells=[];events=[];sky_edges=[]
        for i in range(301):
            f=np.asarray(frame(name,i))[31:]
            g=f[:,:640,:3].astype('f')@np.array([.2126,.7152,.0722],'f')
            z=cv.resize(g[150:330,20:620],(400,180),interpolation=cv.INTER_AREA)
            cells.append((z-cv.GaussianBlur(z,(13,13),2)).reshape(9,20,20,20).std((1,3)))
            y=f[:,640:,:3].max(2)>100
            v,u=np.nonzero(y)
            small=np.zeros((194,346),bool)
            small[(v*194/360).astype(int),(u*346/640).astype(int)]=True
            events.append(stats(small))
        ref=np.median(cells[:20],0)
        ok=ref>=2
        area=((np.array(cells)<=.6*ref)&ok).sum((1,2))/ok.sum()
        np.savetxt(dest/f'visible{name}.csv',np.c_[area,sky,events],delimiter=',',header='area,sky,active,right,isolated,largest',comments='')
        print(name,'total events',np.load(d/'events.npz')['t'].size)
        for key,series in [('area',area),('sky',sky)]:
            diff=series[15:]-series[:-15]
            print(key,'rise/drop',diff.max(),-diff.min(),'VI/VII',np.median(series[phase==6]),np.median(series[phase==7]))
        print('center min 4:6',loc['center'][120:181].min(),'texture',np.nanmedian(loc['texture']),'events VI',np.nanmedian(np.array(events)[phase==6],0))
if __name__=='__main__':evaluate()
