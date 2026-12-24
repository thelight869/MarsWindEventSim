from base98 import *
def average(a,s):
 x,y,z=np.array(a.shape)//s
 return a.reshape(x,s,y,s,z,s).mean((1,3,5),dtype=np.float64)
def rel(a,b):return abs(a-b).sum()/max(1.e-10,np.abs(b).sum())
with (root/'common.csv').open('x') as f:
 w=csv.writer(f);w.writerow('frame,ref_to_fine_1m,fine_to_high_1m,fine_to_high_025m,subcell_L1,coarsening_rel,cv_nonzero'.split(','))
 for i in range(301):
    path=root/'high01'/f'{i:03}.npy'
    for _ in range(1200):
        if path.exists():break
        time.sleep(.5)
    hi=np.load(path,mmap_mode='r')
    mid=np.load(root/'fine01'/path.name)
    lo=np.load(Path('outputs/event97/ref')/path.name)
    assert hi.shape==(640,320,96) and np.isfinite(hi).all() and hi.min()>=0
    q=average(hi,2);p=average(q,4);b=average(mid,4)
    v=hi.sum(dtype=float);err=abs(q.sum()*8-v)/max(1.e-12,v)
    assert err<1e-10
    sub=abs(q[:,None,:,None,:,None]-hi.reshape(320,2,160,2,48,2)).sum()/max(1.e-10,v)
    n=np.count_nonzero(hi);cv=np.sqrt(max(0,(hi*hi).sum(dtype=float)*n/v**2-1)) if v else 0
    w.writerow([i,rel(average(lo,2),b),rel(b,p),rel(mid,q),sub,err,cv]);f.flush()
    if i%60==0:print(i,rel(b,p),err,flush=True)
