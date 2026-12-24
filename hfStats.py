from pathlib import Path
import cv2 as cv,numpy as np,csv,sys
cv.setNumThreads(1)
d=Path('outputs/hf01')
def get(rate):
 p=d/f'IEBCS{rate}.npz' if rate else Path('outputs/volumeF99pair01S/gust_front/IEBCS.npz')
 with np.load(p) as e:return [e[k].astype('int64') for k in 'xytp']
def cc(X,Y):
 if not len(X):return 0,0,0
 m=np.zeros((194,346),'uint8');m[Y*194//360,X*346//640]=1
 z=cv.connectedComponentsWithStats(m,connectivity=8)[2][1:,4]
 return z.sum(),z.max(),(z==1).sum()
def stats(rate):
 x,y,t,p=get(rate)
 assert (np.diff(t)>=0).all() and t.min()>0 and t.max()<=10000000
 print(rate,len(t),flush=True)
 with open(d/f'stats{rate}.csv','w') as f:
    w=csv.writer(f);w.writerow('rate,phase,ms,n,events,on,roi,empty,activeSum,largestSum,singlesSum,largestMedianShare,peak1msSum,first1msSum,nativeSum'.split(','))
    for count in [300,1000,2000,10000]:
        edges=np.rint(np.linspace(0,1e7,count+1)).astype(int)
        ix=t.searchsorted(edges,side='right')
        a=[]
        for j,(l,h) in enumerate(zip(ix,ix[1:])):
            X=x[l:h];Y=y[l:h];T=t[l:h]
            A,L,I=cc(X,Y)
            peak=(np.searchsorted(T,T+1000)-np.arange(h-l)).max(initial=0)
            a.append([h-l,(p[l:h]>0).sum(),((X>=256)&(X<384)&(Y>=25)&(Y<105)).sum(),h==l,A,L,I,L/A if A else np.nan,peak,(T<=edges[j]+1000).sum(),len(np.unique(Y*640+X))])
        a=np.array(a)
        for key,l,h in [('all',0,300),('7s',209,210),('around',195,225),('dense',204,219)]+[(str(i+1),l,h) for i,(l,h) in enumerate(zip([0,93,130,160,189,199,269],[93,130,160,189,199,269,300]))]:
            if count!=300 and key=='7s':continue
            r=a[round(l*count/300):round(h*count/300)]
            row=r.sum(0);row[7]=np.nanmedian(r[:,7]) if row[4] else np.nan
            w.writerow([rate,key,10000/count,len(r),*row])
        if count==300:np.savetxt(d/f'windows{rate}.csv',a,delimiter=',',header='events,on,roi,empty,active,largest,singles,largestShare,peak1ms,first1ms,native',comments='')
    A=np.array([cc(x[i:i+1000],y[i:i+1000]) for i in range(0,len(t)-999,1000)])
    np.savetxt(d/f'equal{rate}.csv',A,fmt='%d',delimiter=',',header='active,largest,singles',comments='')
if __name__=='__main__':
 for rate in sys.argv[1:]:stats(int(rate))
