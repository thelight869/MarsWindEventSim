from mstorm_common import *
from hfStats import cc
def table(r):
 e,t=stream(r)
 data=np.genfromtxt(folder(r)/'denseLight1920.csv',delimiter=',',names=True)
 assert len(data)==19200
 with open(folder(r)/'windows10.csv' if r!=30 else base/'windows30.csv','w') as f,open(base/f'scores{r}.csv','w') as g:
    a=csv.writer(f);w=csv.writer(g)
    a.writerow('mode,end_us,n,on,region,active640,occupied346,largest346,single346'.split(','))
    w.writerow('Hz,mode,phase,nWindows,events,on,centralEvents,emptyPct,activeMedian,largestSize,largestMedianPct,largestWeightedPct,isolatedWeightedPct,alphaMean,centralAlpha,centralLogTV'.split(','))
    for mode,ends,width in [('full',frames,0),('1ms',np.arange(1000,10000001,1000),1000),('2ms',np.arange(2000,10000001,2000),2000),('sample1',frames,1000),('sample2',frames,2000)]:
        begin=ends-width if width else np.r_[0,ends[:-1]]
        lo=t.searchsorted(begin,'right');hi=t.searchsorted(ends,'right')
        rows=[]
        for ts,l,h in zip(ends,lo,hi):
            z=e[l:h];x=z['x'].astype(int);y=z['y'].astype(int)
            roi=((x>=256)&(x<384)&(y>=25)&(y<105)).sum()
            row=[ts,h-l,(z['p']>0).sum(),roi,len(np.unique(y*640+x)),*cc(x,y)]
            a.writerow([mode,*row]);rows.append(row)
        q=np.array(rows)
        if not mode.startswith('sample'):assert q[:,1].sum()==len(e)
        for phase,l,h in [('all',0,300),('gust',81,99),('dense',204,219),('7s',209,210)]+[(str(i+1),l,h) for i,(l,h) in enumerate(zip([0,93,130,160,189,199,269],[93,130,160,189,199,269,300]))]:
            b=q[(q[:,0]>round(l*1e6/30))&(q[:,0]<=round(h*1e6/30))]
            c=b[b[:,1]>0]
            m=data[l*64:h*64]
            s=[r,mode,phase,len(b),*b[:,1:4].sum(0),100*(1-len(c)/len(b)),np.median(b[:,4]),np.median(c[:,6]),100*np.median(c[:,6]/c[:,5]),100*c[:,6].sum()/c[:,5].sum(),100*c[:,7].sum()/c[:,5].sum(),m['opacity'].mean(),m['center'].mean(),m['centerDelta'].sum()]
            w.writerow(s)
            if phase=='all' or (mode=='full' and phase in ['dense','7s']):print(*s,flush=True)
if __name__=='__main__':table(int(sys.argv[1]))
