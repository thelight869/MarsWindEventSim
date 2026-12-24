from linux_video import *
with open('logs/event_windows.csv','x') as f:
 w=csv.writer(f);w.writerow('take,ms,windows,empty,events,on,off,timestamps,iso_nonempty,largest_nonempty,n500,iso500,largest500'.split(','))
 for k in ['92r','L92r','L97ref']:
    with np.load(folder(k)/'events.npz') as z:x,y,t,p=[z[key] for key in 'xytp']
    assert t.min()>0 and t.max()<=10000000 and np.all(np.diff(t)>=0)
    for n in (10000,2000,1000,300):
        bounds=np.rint(np.linspace(0,10000000,n+1)).astype(int)
        idx=np.searchsorted(t,bounds,side='right')
        q=[]
        for l,r in zip(idx,idx[1:]):
            if l==r:continue
            m=np.zeros((194,346),'uint8')
            m[(y[l:r]*194./360).astype(int),(x[l:r]*346./640).astype(int)]=1
            cells=cv.connectedComponentsWithStats(m,connectivity=8)[2][1:,4]
            a=int(m.sum());q.append([a,(cells==1).sum()/a,cells.max()/a])
        q=np.array(q);b=q[(q[:,0]>=500)&(q[:,0]<1500)]
        w.writerow([k,10000/n,n,n-len(q),len(t),int((p>0).sum()),int((p<0).sum()),len(np.unique(t)),*np.median(q[:,1:],0),len(b),*np.median(b[:,1:],0)])
