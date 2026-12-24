import th01common as common
from pathlib import Path
common.root=Path("outputs/light01")
from th01common import *
sizes={r:mask.sum() for r,mask in regions.items()}
def counts(X,Y):
 if not len(X):return (0,0,0)
 # Use native connectivity in each ROI, cropped to its support.
 x=X-X.min();y=Y-Y.min()
 g=np.zeros((int(y.max())+1,int(x.max())+1),'uint8')
 g[y,x]=1
 sz=cv.connectedComponentsWithStats(g,connectivity=8)[2][1:,4]
 return int(sz.sum()),int(sz.max()),int((sz==1).sum())
def run(code):
 e,t=get(code);dest=root/str(code);dest.mkdir(exist_ok=True)
 print(code,len(t),flush=True)
 with open(dest/'stats.csv','w') as f:
    w=csv.writer(f);w.writerow('threshold,period,roi,window,pixels,windows,events,on,events_per_pixel,coverage_pct,empty_pct,median_active,weighted_largest_pct,median_largest_size,p95_largest_size,median_largest_pct,isolated_pct'.split(','))
    for slow in [False,True]:
        starts,ends,j=clock(slow)
        idx=np.r_[0,t.searchsorted(ends,'right')]
        assert idx[-1]==len(t)
        table={r:[] for r in [*regions,'all346']}
        for i,(l,h) in enumerate(zip(idx,idx[1:])):
            z=e[l:h];X=z['x'].astype(int);Y=z['y'].astype(int)
            for r,mask in regions.items():
                sel=mask[Y,X]
                table[r].append(counts(X[sel],Y[sel]))
            table['all346'].append(cc(X,Y))
        table={r:np.array(v) for r,v in table.items()}
        mode='2ms' if slow else 'full'
        np.savez_compressed(dest/(mode+'.npz'),ends=ends,events=np.diff(idx),**table)
        for period,(L,H) in periods.items():
            chosen=(ends>L)&(ends<=H)
            l,h=t.searchsorted([L,H],side='right')
            z=e[l:h];X=z['x'].astype(int);Y=z['y'].astype(int)
            for r,u in table.items():
                a,b,c=u[chosen].T
                v=a>0
                if r=='all346':
                    sel=np.ones(len(z),bool);N=346*194
                    active=np.unique((Y*194//360)*346+X*346//640).size
                else:
                    sel=regions[r][Y,X];N=sizes[r]
                    active=np.unique(Y[sel]*640+X[sel]).size
                row=[code/100,period,r,mode,N,len(a),sel.sum(),(z['p'][sel]>0).sum(),sel.sum()/N,100*active/N,100*(~v).mean(),np.median(a)]
                if v.any():row.extend([100*b.sum()/a.sum(),np.median(b[v]),np.percentile(b[v],95),100*np.median(b[v]/a[v]),100*c.sum()/a.sum()])
                else:row.extend(['']*5)
                w.writerow(row)
        print(mode,'complete',flush=True)
 if code==24:
    orig=np.genfromtxt(folder(240)/'windows10.csv',names=True,dtype=None,delimiter=',',encoding='utf8')
    for mode in ['full','2ms']:
        q=orig[orig['mode']==mode];v=np.load(dest/(mode+'.npz'))
        assert np.array_equal(v['events'],q['n']) and np.array_equal(v['all346'][:,1],q['largest346'])
    print('original windows matched')
if __name__=='__main__':run(int(sys.argv[1]))
