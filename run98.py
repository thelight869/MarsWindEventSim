from gpu98 import *
import sys,json,os
h=float(sys.argv[1]);name=sys.argv[2];d=root/name
steps=int(sys.argv[3]) if len(sys.argv)>3 else 34
stop=int(sys.argv[4]) if len(sys.argv)>4 else 300
d.mkdir(exist_ok='--resume' in sys.argv)
v=make(h,Full,steps)
state=['time','c','bed','activity','active','loads','pressure','budget']
start=0
if '--resume' in sys.argv:
    data=T.load(d/'restart.pt',map_location='cuda')
    assert data['config']==v.cfg
    for k in state:setattr(v,k,data[k])
    start=data['frame']+1
    # refresh every 30 Hz step; deterministic patch cache reconstructed by seed
    rows=list(csv.reader((d/'run.csv').open()))
    with (d/'run.csv').open('w') as f:csv.writer(f).writerows(rows[:start+1])
else:
    (d/'config.json').write_text(json.dumps(v.cfg,indent=2))
    print('device',T.cuda.get_device_name(),T.__version__,v.c.shape,'volume',v.open.sum().item()*h**3,'area',v.erodible.sum().item()*h*h)
    v.c[1:6,1:6,-6:-1]=1
    for _ in range(3):v.step(1/30,6.8,180,0,True)
    closed=abs(v.c.double().sum().item()-125)/125
    print('closed',closed,'min',v.c.min().item())
    assert closed<=.01 and v.c.min()>=0
    del v
    v=make(h,Full,steps)
T.cuda.reset_peak_memory_stats()
with (d/'run.csv').open('a' if start else 'x') as f:
 w=csv.writer(f)
 if not start:w.writerow('frame,step_s,elapsed_s,peak_MiB,n,min,max,inventory,added,lost,bed,rel,div_before,div_after,max_abs,bad'.split(','))
 tic=time.perf_counter()
 for i in range(start,stop+1):
    T.cuda.synchronize();t=time.perf_counter()
    v.step(1/30 if i else 0,6.8,180,1);T.cuda.synchronize();sec=time.perf_counter()-t
    a=v.c.cpu().numpy()
    assert np.isfinite(a).all() and a.min()>=0
    m=a.sum(dtype=float)*h**3
    added,lost,bed=v.budget.tolist()
    rel=abs(m+lost-added)/max(added,1e-12)
    assert rel<=.01,(i,rel)
    p=Path(f'outputs/event97/ref/{i:03}.npy') if h==.5 else root/f'cpu{h}'/f'{i}.npy'
    err=bad=''
    if p.exists():
        ref=np.load(p);err=float(abs(a-ref).max());bad=int((~np.isclose(a,ref,atol=1e-6,rtol=1e-5)).sum())
    if h<.5:
        np.save(d/'temp.npy',a);(d/'temp.npy').replace(d/f'{i:03}.npy')
    row=[i,sec,time.perf_counter()-tic,T.cuda.max_memory_allocated()/2**20,v.last_n,a.min(),a.max(),m,added,lost,bed,rel,*v.div.tolist(),err,bad]
    w.writerow(row);f.flush()
    if i%10==0 or bad:print(*row)
    if bad:raise RuntimeError('CPU mismatch')
    if i%30==0 or i==stop:
        ck={k:getattr(v,k) for k in state};ck.update(frame=i,config=v.cfg)
        T.save(ck,d/'temp.pt');(d/'temp.pt').replace(d/'restart.pt')
        if h==.25 and i in (150,270):os.link(d/'restart.pt',d/f'step{i}.pt')
        del ck
