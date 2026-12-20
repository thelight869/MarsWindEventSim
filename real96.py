from cross95 import read,gray,Path,np,dv,csv,cv
out=Path('outputs/event96')
rows=[]
for path in sorted(Path('outputs/motion4').glob('1???.npz')):
 a=np.load(path);d=dv.io.MonoCameraRecording(str(Path(__import__('os').environ['MARS_AEDAT_ROOT'])/str(a['source'])))
 lo,hi=d.getTimeRange();ts=a['ts'];w=a['wind']
 for i in range(1,len(ts)-1):
    if not (0<w[i]<2 or 6<=w[i]<8):continue
    if min(np.diff(ts[i-1:i+2]))<.8:continue
    start=round(ts[i]*1e6)-400000;end=start+800000
    if start<lo or end>hi:continue
    f=d.getFramesTimeRange(start,end)
    if len(f)<22:continue
    b=d.getEventsTimeRange(start,end+1).numpy().copy()
    t,x,y,p=[b[k] for k in b.dtype.names]
    ok=(t>start)&(t<=end)&(y>=33)&(y<227)
    t=t[ok]-start;x=x[ok];y=y[ok]-33;p=p[ok]
    img=np.stack([r.image[33:227,:,::-1] for r in f])
    g=np.log(gray(img)+1e-4)
    delta=np.diff(g,axis=0);z=delta-delta.mean((1,2),keepdims=True)
    corr=((z[:,:,1:]*z[:,:,:-1]).mean((1,2))+(z[:,1:]*z[:,:-1]).mean((1,2)))/(2*z.var((1,2))+1e-15)
    a1=np.diff(g[::5],axis=0)
    u=a1-a1.mean((1,2),keepdims=True)
    rho5=((u[:,:,1:]*u[:,:,:-1]).mean((1,2))+(u[:,1:]*u[:,:-1]).mean((1,2)))/(2*u.var((1,2))+1e-15)
    edges=np.rint(np.arange(25)*1e6/30)
    idx=t.searchsorted(edges,side='right')
    iso=[];largest=[]
    for l,r in zip(idx,idx[1:]):
        if r==l:continue
        m=np.zeros((194,346),'uint8');m[y[l:r],x[l:r]]=1
        sizes=cv.connectedComponentsWithStats(m,connectivity=8)[2][1:,4]
        iso.append((sizes==1).sum()/sizes.sum());largest.append(sizes.max()/sizes.sum())
    rows.append([path.stem,i,w[i],len(f),np.median([r.exposure.total_seconds()*1e6 for r in f]),img.mean(),len(t)/.8,np.mean(p) if len(p) else np.nan,np.median(corr),np.median(rho5),np.median(np.abs(delta)),np.median(iso) if iso else np.nan,np.median(largest) if iso else np.nan])
 print(path.stem,len(rows),flush=True)
with open(out/'real.csv','w',newline='') as f:
 wr=csv.writer(f);wr.writerow('clip sample wind frames exposure_us brightness eps on rho rho5 mad isolated largest'.split());wr.writerows(rows)
