from probe_dust import *
from export8 import Image,cv
from src.evis import EvisSensor
from src.events import srgb_to_linear
sys.path[:0]=['third_party/EVIS-isaac','third_party/IEBCS/src']
from dvs_sensor import DvsSensor
out=Path('outputs/event95')
out.mkdir(exist_ok=True)
cv.setNumThreads(1)
def read(p):
    a=np.load(p)
    d=dv.io.MonoCameraRecording(str(Path(__import__('os').environ['MARS_AEDAT_ROOT'])/str(a['source'])))
    ts=np.rint(a['t']*1e6).astype('int64')
    f=d.getFramesTimeRange(int(ts[0]-1),int(ts[-1]+2))
    assert np.array_equal(ts,[r.timestamp for r in f])
    images=np.stack([r.image[33:227,:,::-1] for r in f])
    assert np.array_equal(images,a['frames'][:,33:227,:,::-1])
    b=d.getEventsTimeRange(int(ts[0]),int(ts[-1]+1)).numpy().copy()
    t,x,y,pol=[b[k] for k in b.dtype.names]
    ok=(t>ts[0])&(t<=ts[-1])&(y>=33)&(y<227)
    w=a['wind'][np.abs(a['ts'][:,None]-a['t']).argmin(0)]
    return ts-ts[0],images,(t[ok]-ts[0],x[ok],y[ok]-33,pol[ok]),w,[r.exposure.total_seconds()*1e6 for r in f]
def gray(rgb):
    return srgb_to_linear(rgb)@np.array([.2126,.7152,.0722],'f')
def run(key,labels,T,lights):
    np.random.seed(42)
    v=EvisSensor(.24)
    s=DvsSensor(key)
    s.initCamera(346,194,100,10,100,40,.24,.24,.01,.001,.001)
    s.bgn_pos_next.fill(1000000000);s.bgn_neg_next.fill(1000000000)
    a=[];b=[]
    for i,(t,g) in enumerate(zip(T,lights)):
        # log(g+1e-4) in both paths, up to an additive constant.
        e=v.sample(np.repeat((g+9e-5)[...,None],3,axis=2),int(t))
        a.append(e)
        q=g.astype(float)*1e4
        if not i:s.init_image(q);continue
        r=s.update(q,int(t-T[i-1]))
        b.append(tuple(z[:r.i].copy() for z in (r.ts,r.x,r.y,r.p)))
    e=np.concatenate(a)
    save(key,labels[0],[e[k] for k in 'txyp'],T)
    save(key,labels[1],[np.concatenate(z) for z in zip(*b)],T)
def save(key,label,data,T):
    t,x,y,p=data
    idx=np.argsort(t,kind='stable')
    idx=idx[(t[idx]>0)&(t[idx]<=T[-1])]
    assert np.all(x[idx]<346) and np.all(y[idx]<194)
    np.savez_compressed(out/(key+label+'.npz'),t=t[idx].astype('int64'),x=x[idx],y=y[idx],p=p[idx])
    print(key,label,len(idx),len(t)-len(idx),flush=True)
if __name__=='__main__':
    for j,p in enumerate(sorted(Path('outputs/motion4').glob('1???.npz'))):
        key=p.stem
        T,aps,events,w,exp=read(p)
        ids=np.rint(T*240/1e6).astype(int)+j*240
        assert ids[-1]<=2400 and np.all(np.diff(ids)>0)
        V=np.rint(ids*1e6/240).astype('int64')-j*1000000
        assert abs(T-V).max()<=2084
        sim=np.stack([cv.resize(np.array(Image.open(f'outputs/event94/rgb/{i:05d}.png')),(346,194),interpolation=cv.INTER_AREA) for i in ids])
        np.savez(out/(key+'.npz'),T=T,V=V,ids=ids,w=w,exp=exp,aps=aps,sim=sim)
        save(key,'E',events,T)
        run(key,'BD',T,gray(aps))
        run(key,'AC',V,gray(sim))
