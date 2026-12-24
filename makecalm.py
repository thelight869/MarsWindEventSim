s=open('eddy_run.py').read().replace("outputs/sgs02","outputs/grain01/control").replace("import eddy_drift","import eddy_drift,calm_profile as cp")
s=s.replace("state=T.load(ck,", "state=T.load('outputs/sgs02/pair240.pt',")
s=s.replace('min(297,int(t)-1)','min(297 if t<300 else 597,int(t)-1)').replace('for j in list(anchors):','if k>max(anchors,default=k)+1:k=max(anchors)\n for j in list(anchors):')
s=s.replace(' # Face velocities',' factor=cp.wind(b.time)\n if factor<1:\n    for face in faces:face.mul_(factor)\n # Face velocities')
s=s.replace(' b.boundaries()',''' b.boundaries()
 if factor<1:
    b.ratio.mul_(factor)
    for _,_,src in b.extra:src.mul_(cp.supply(b.time))
    b.extra_rate*=cp.supply(b.time)''')
s=s.replace(' assert ((rateSum+23',' if factor<1:\n    for u,v in zip(dustU,U):u.lerp_(v,1-factor)\n assert ((rateSum+23')
s=s.replace('t0=time.monotonic()', '''t0=time.monotonic()
exchange_net=0.
exlog=open(base/'exchange.csv','x',buffering=1)
print("t,wind_scale,supply_scale,exchange_rate,net_removed",file=exlog)''').replace('start),301','start),601').replace('w.sources(h,0,-1,1)','w.sources(h,0,-1,cp.supply(w.time))')
s=s.replace('        ys[r].append(obs(w))','''        if tick>=19200:
            # Book net mass change across the world-volume exchange step.
            weight=-math.expm1(-cp.exchange(w.time)*h)
            before=w.c.sum(dtype=T.double)
            w.c.lerp_(b.c,weight)
            exchange_net=exchange_net+(before-w.c.sum(dtype=T.double))*w.h**3
        ys[r].append(obs(w))''')
s=s.replace('rel=abs(m+lost-added','rel=abs(m+lost+float(exchange_net)-added').replace('    save(r,i,data)','''    print(w.time,cp.wind(w.time),cp.supply(w.time),cp.exchange(w.time),float(exchange_net),sep=',',file=exlog)
    if i<=300:
        diff=np.max(abs(data-np.load(f"outputs/sgs02/240/{i:03}.npy")))
        print("overlap",i,diff,flush=True)
        assert diff<.001
    else:save(r,i,data)''').replace('if i%15==0 and i<300:', 'if i%60==0 and i>=360:')
open('calm_run.py','w').write(s)
