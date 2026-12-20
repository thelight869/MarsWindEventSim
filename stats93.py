from probe_dust import *
import cv2 as cv
cv.setNumThreads(1)
out=Path('outputs/event93');out.mkdir(exist_ok=True)
def measure(key,t,x,y,p,wind):
    assert len(t) and np.all(t[1:]>=t[:-1])
    px=y.astype(int)*346+x.astype(int)
    order=np.argsort(px,kind='stable')
    gaps=np.diff(t[order])[np.diff(px[order])==0]
    print(key,len(t),len(np.unique(t)),np.percentile(gaps,[10,50,90]),flush=True)
    with open(out/(key+'.csv'),'w',newline='') as file:
        w=csv.writer(file)
        w.writerow('hz bin wind count unique on active isolated largest right'.split())
        for hz in [1000,200,100,30]:
            # (start,end] with rounded microsecond boundaries
            edges=np.rint(np.arange(10*hz+1)*1e6/hz).astype('int64')
            idx=t.searchsorted(edges,side='right')
            speed=wind((edges[1:]+edges[:-1])/2e6)
            assert idx[0]==0 and idx[-1]==len(t)
            for i,(l,r) in enumerate(zip(idx,idx[1:])):
                if r==l:
                    w.writerow([hz,i,speed[i],0,0,0,0,'','','']);continue
                m=np.zeros(194*346,'uint8');m[px[l:r]]=1
                q=m.reshape(194,346)
                b=cv.connectedComponentsWithStats(q,connectivity=8)[2][1:,4]
                n=int(b.sum())
                w.writerow([hz,i,speed[i],r-l,1+np.count_nonzero(np.diff(t[l:r])),(p[l:r]>0).sum(),n,(b==1).sum()/n,b.max()/n,q[:,173:].sum()/n])
if sys.argv[1]=='real':
    for path in sorted(Path('outputs/motion4').glob('1???.npz')):
        a=np.load(path)
        d=dv.io.MonoCameraRecording(str(Path(__import__('os').environ['MARS_AEDAT_ROOT'])/str(a['source'])))
        assert d.getEventResolution()==(346,260)
        lo,hi=d.getTimeRange()
        start=int(np.clip(round(a['t'].mean()*1e6)-5000000,lo,hi-10000001))
        b=d.getEventsTimeRange(start,start+10000001).numpy().copy()
        t,x,y,p=[b[k] for k in b.dtype.names]
        mask=(y>=33)&(y<227)&(t>start)&(t<=start+10000000)
        ts=a['ts']-start/1e6
        print(path.stem,start,ts[0],ts[-1],flush=True)
        measure(path.stem,t[mask]-start,x[mask],y[mask]-33,p[mask],lambda s:a['wind'][abs(s[:,None]-ts).argmin(1)])
else:
    for f in [30,120,240]:
        key='sim'+str(f)
        a=np.load(out/(key+'.npz'))
        measure(key,a['t'].astype('int64'),(a['x']*346./640).astype(int),(a['y']*194./360).astype(int),a['p'],lambda s:np.full(len(s),6.8))
