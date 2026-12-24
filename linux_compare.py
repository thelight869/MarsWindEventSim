from linux_video import *
import json
def keys(tag):
 with np.load(folder(tag)/'events.npz') as e:
    x,y,t,p=[e[k].astype(np.int64) for k in 'xytp']
    return np.sort(((t*360+y)*640+x)*2+(p>0))
a,b=keys('92r'),keys('L92r')
k,n=np.unique(a,return_counts=True)
m=np.searchsorted(b,k,'right')-np.searchsorted(b,k)
common=int(np.minimum(m,n).sum())
print('exact (x,y,t,p) incl multiplicity',common,len(a)-common,len(b)-common)
for name in ('92r','L92r','L97ref'):
 if not (folder(name)/'events.npz').exists():continue
 q=stream(name);s=q[(q[:,2]>=500)&(q[:,2]<1500)]
 print(name,q[:,1].sum(),len(s),*np.nanmedian(s[:,3:],0),*np.nanmedian(q[60:,3:],0))
 if name.startswith('L') and (bench.root/name/'summary.csv').exists():
    for tag in (name[1:],name):
        f=bench.root/tag
        print(tag,[r['metric'] for r in csv.DictReader((f/'checks.csv').open(encoding='utf-8-sig')) if r['result']!='pass'])
        print((f/'summary.csv').read_text().splitlines()[1])
    for file in ['frames','phases']:
        x,y=[np.genfromtxt(bench.root/t/(file+'.csv'),names=True,delimiter=',',encoding='utf-8-sig') for t in (name[1:],name)]
        print(file,[(k,float(np.nanmax(abs(x[k]-y[k])))) for k in x.dtype.names if not np.array_equal(x[k],y[k],equal_nan=True)])
