import torch as t,numpy as np,time,sys
from src.projection import project
from projection_probe import project as gpu
print(t.__version__,t.version.cuda,t.cuda.device_count(),[t.cuda.can_device_access_peer(i,1-i) for i in range(2)])
def bench(f,n=5):
    f()
    def sync():
        for i in range(2):t.cuda.synchronize(i)
    sync()
    times=[]
    for i in range(n):
        start=time.perf_counter()
        f()
        sync()
        times.append((time.perf_counter()-start)*1000)
    return round(np.median(times),4)
for h in [.5,.25]:
    shape=tuple(int(i/h) for i in (80,40,12))
    rng=np.random.default_rng(42)
    args=(rng.normal(size=shape+(3,)).astype('f'),rng.random(shape)>.1,np.zeros(shape,'f'))
    x=[t.from_numpy(a).cuda() for a in args]
    t.cuda.reset_peak_memory_stats()
    b=gpu(*x,34)
    tm=bench(lambda:gpu(*x,34))
    print(h,'gpu ms',tm,'peak MiB',t.cuda.max_memory_allocated()/2**20,'cpu ms',bench(lambda:project(*args,34),3))
    a=project(*args,34)
    for u,v in zip([*a[0],*a[1:]],[*b[0],*b[1:]]):
        print('max abs',abs(u-v.cpu().numpy()).max(),'bad',np.count_nonzero(~np.isclose(u,v.cpu().numpy(),rtol=1e-5,atol=1e-6)))
host=t.ones(2**24,pin_memory=True)
g=[host.to('cuda:'+str(i)) for i in range(2)]
for i in range(2):
    for dst,src in [(g[i],host),(host,g[i]),(g[1-i],g[i])]:
        ms=bench(lambda:dst.copy_(src,non_blocking=True),9)
        print(src.device,dst.device,'GB/s',round(67.108864/ms,2))
sys.path.insert(0,'third_party/EVIS-isaac')
from src.evis import EvisSensor
sensor=EvisSensor(.24)
for i in range(6):
    start=time.perf_counter()
    ev=sensor.sample(np.full((360,640,3),.2+.2*(i%2),'f'),round(i*1e6/30))
    print('EVIS CPU',i,len(ev),round(1000*(time.perf_counter()-start),3))
