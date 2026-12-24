from th01common import *
root=Path('outputs/grain01')
def clock(slow):
 ends=np.arange(2000,20000001,2000) if slow else np.rint(np.arange(1,2401)*1e6/120).astype(int)
 starts=np.r_[0,ends[:-1]]
 return starts,ends,np.rint((ends+starts)*.5*1920/1e6).astype(int)
def get(code):
 path=root/sys.argv[1]/str(code)/'events.npz'
 with np.load(path) as z:
    e=np.empty(len(z['t']),EVENT_DTYPE)
    for k in 'xytp':e[k]=z[k]
 t=e['t'].copy();assert np.all(np.diff(t)>=0) and t.min()>0 and t.max()<=2e7
 return e,t
periods=dict(periods,all=(0,20000000),original=(0,10000000),recovery=(10000000,20000000),end=(19000000,20000000))
