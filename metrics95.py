from cross95 import *
def cc(m):
    n=m.sum()
    if n==0:return [0,np.nan,np.nan]
    sizes=cv.connectedComponentsWithStats(m.astype('uint8'),connectivity=8)[2][1:,4]
    return [n,(sizes==1).sum()/n,sizes.max()/n]
def delta(d):
    z=d-d.mean()
    power=np.abs(np.fft.rfft2(z))**2
    freq=np.hypot(np.fft.fftfreq(194)[:,None],np.fft.rfftfreq(346))
    power[:,1:-1]*=2
    rho=[]
    for k in range(1,18):
        rho.append(((z[:,k:]*z[:,:-k]).mean()+(z[k:]*z[:-k]).mean())/(2*z.var()+1e-15))
    hf=power[freq>.25].sum()/max(power.sum(),1e-15)
    a=abs(d)
    m=a>=.24
    cut=np.partition(a.ravel(),-800)[-800]
    rank=(a>=cut)&(a>0)
    return [rho[0],next((k+1 for k,v in enumerate(rho) if v<1/np.e),18),hf,np.mean(abs(np.diff(d,axis=1))),np.mean(np.sign(d[:,1:])*np.sign(d[:,:-1])),*cc(m),*cc(rank)]
def write(name,header,rows):
    with open(out/(name+'.csv'),'w',newline='') as f:
        w=csv.writer(f);w.writerow(header.split());w.writerows(rows)
events=[];fields=[]
for p in sorted(out.glob('1???.npz')):
    a=np.load(p);key=p.stem
    for label in 'ABCDE':
        b=np.load(out/(key+label+'.npz'))
        t,x,y=[b[k] for k in 'txy']
        assert np.all(t[1:]>=t[:-1])
        stop=min(a['T'][-1],a['V'][-1])
        for hz in [30,100,1000]:
            edges=np.rint(np.arange(int(stop*hz/1e6)+1)*1e6/hz)
            idx=t.searchsorted(edges,side='right')
            for i,(l,r) in enumerate(zip(idx,idx[1:])):
                mask=np.zeros((194,346),'uint8')
                mask[y[l:r],x[l:r]]=1
                events.append([key,label,hz,i,a['w'][abs(a['T']-edges[i]).argmin()],r-l,len(np.unique(t[l:r])),*cc(mask)])
    for name in ['aps','sim']:
        g=np.log(gray(a[name])+1e-4)
        for i,d in enumerate(np.diff(g,axis=0)):
            fields.append([key,name,i,a['w'][i],*delta(d)])
    print(key,flush=True)
write('events','clip group hz index wind n unique active isolated largest',events)
write('fields','clip source index wind rho length highfreq gradient sign active isolated largest rank_n rank_iso rank_largest',fields)
