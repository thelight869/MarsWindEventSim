from hfStats import cc,np,csv,Path,cv
from src.events import EVENT_DTYPE
d=Path('outputs/hf02')
rates=[480,960,1920]
def get(r):
 p=d/f'IEBCS{r}.npz'
 if r>=960:p=d/f'denseIEBCS{r}.npz'
 with np.load(p) as f:
    e=np.empty(len(f['t']),EVENT_DTYPE)
    for k in 'xytp':e[k]=f[k]
 t=e['t'];assert np.all(np.diff(t)>=0) and t[0]>0 and t[-1]<=10000000
 return e
def table(e,width,sampled):
 t=e['t'];starts=[];out=[]
 ends=np.rint(np.arange(1,1201)*1e6/120).astype(int) if sampled else np.arange(width,10000001,width)
 lo=np.searchsorted(t,ends-width,'right');hi=np.searchsorted(t,ends,'right')
 for ts,l,h in zip(ends,lo,hi):
    z=e[l:h];x=z['x'].astype(int);y=z['y'].astype(int)
    A,L,I=cc(x,y)
    out.append([ts,h-l,int((z['p']>0).sum()),A,L,I,L/A if A else np.nan,len(np.unique(y*640+x))])
 return np.array(out)
def main():
 with open(d/'metrics.csv','w') as f:
    w=csv.writer(f);w.writerow('Hz,mode,ms,phase,windows,events,emptyPct,medianActiveNative,medianLargestPct,weightedLargestPct,medianLargestPixels,medianNonEmptyEvents,shareAllEventsPct'.split(','))
    for rate in rates:
        e=get(rate)
        for sampled in [False,True]:
            for width in [1000,5000]:
                mode='120fps' if sampled else 'continuous'
                a=table(e,width,sampled)
                if not sampled:assert a[:,1].sum()==len(e)
                np.savetxt(d/f'{mode}-{rate}-{width}.csv',a,delimiter=',',fmt='%.10g',header='end_us,n,on,active346,largest346,isolated346,largestFraction,active640',comments='')
                for phase,start,end in [('all',0,300),('dense',204,219),('gust',60,120)]+[(str(i+1),l,h) for i,(l,h) in enumerate(zip([0,93,130,160,189,199,269],[93,130,160,189,199,269,300]))]:
                    b=a[(a[:,0]>round(start*1e6/30))&(a[:,0]<=round(end*1e6/30))]
                    c=b[b[:,1]>0]
                    v=[rate,mode,width//1000,phase,len(b),int(b[:,1].sum()),100*(1-len(c)/len(b)),np.median(b[:,7]),100*np.median(c[:,6]),100*c[:,4].sum()/c[:,3].sum(),np.median(c[:,4]),np.median(c[:,1]),100*b[:,1].sum()/len(e)]
                    w.writerow(v)
                    if phase=='all':print(*[round(float(x),3) if isinstance(x,float) else x for x in v])
if __name__=='__main__':main()
