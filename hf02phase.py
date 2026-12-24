from hf02metrics import *
def phase():
 with open(d/'phase-offset.csv','w') as f:
    w=csv.writer(f);w.writerow(['rate','ms','offset_us','emptyPct','eventPct','medianEvents'])
    ends=np.rint(np.arange(1,1201)*1e6/120).astype(int)
    for r in rates:
        t=get(r)['t'].copy()
        for width in [1000,5000]:
            a=[]
            for delay in np.rint(np.arange(160)*1e6/19200).astype(int):
                # wrap around over full period to keep all 1200 display slots
                h=ends-delay;l=h-width
                n=t.searchsorted(h,'right')-t.searchsorted(l,'right')
                if l[0]<0:n[0]+=len(t)-t.searchsorted(10000000+l[0],'right')
                v=[(n==0).mean()*100,n.sum()/len(t)*100,np.median(n)]
                w.writerow([r,width/1000,delay,*v]);a.append(v)
            a=np.array(a);print(r,width,np.round(a[0],2),np.round(a.min(0),2),np.round(a.max(0),2))
if __name__=='__main__':phase()
