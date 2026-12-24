from mstorm_common import *
import v10common as old
import json
def read(p):return np.genfromtxt(p,names=True,delimiter=',',dtype=None,encoding='utf-8')
p=read(base/'project240-0.csv');q=read(folder(240)/'run0.csv')
assert np.array_equal(p['tick'],np.arange(0,19200,8)) and np.array_equal(q['frame'],np.arange(1,301))
assert (p['post']<=.001).all() and (p['post']/p['pre']<=.001).all() and q['rel'].max()<.0001
print('post,ratio,budget,mass,wall,cycles',p['post'].max(),(p['post']/p['pre']).max(),q['rel'].max(),q['mass'][-1],q['wall'][-1],p['cycles'].sum())
m=np.load('outputs/mvp01/surface.npz')['material']
with open(base/'comparison.csv','w') as f:
 w=csv.writer(f)
 w.writerow('version,period,total,on,off,upper_center,bottom120,full_LCC_pct,2ms_LCC_pct,alphaCenter,alphaCenterMin,centralLogTV'.split(','))
 for name,src in [('V10',old),('MVP01',sys.modules['mstorm_common'])]:
    e,t=src.stream(240)
    scores=read(src.base/'scores240.csv');v=read(src.folder(240)/'denseLight1920.csv')
    assert len(v)==19200
    for mode in ('full','1ms','2ms'):
        assert scores[(scores['mode']==mode)&(scores['phase']=='all')]['events'][0]==len(t)
    for label,L,H in [('all',0,300),('gust',81,99),('gap',120,180),('dense',204,219),('7s',209,210)]+[(str(i+1),l,h) for i,(l,h) in enumerate(zip([0,93,130,160,189,199,269],[93,130,160,189,199,269,300]))]:
        l,h=t.searchsorted(np.rint(np.array([L,H])*1e6/30),'right');z=e[l:h]
        x,y=z['x'],z['y']
        def lcc(mode):
            row=scores[(scores['mode']==mode)&(scores['phase']==label)]
            return row['largestMedianPct'][0] if len(row) else ''
        a=v[L*64:H*64];row=[name,label,len(z),(z['p']>0).sum(),(z['p']<0).sum(),((x>=256)&(x<384)&(y>=25)&(y<105)).sum(),(y>=240).sum(),lcc('full'),lcc('2ms'),a['center'].mean(),a['center'].min(),a['centerDelta'].sum()]
        w.writerow(row)
        if label in ['all','dense','7s','gap']:print(*row)
    if name=='MVP01':print('event counts by static first hit',np.bincount(m[e['y'],e['x']]))
