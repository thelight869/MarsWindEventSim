from grain_common import *
def read(p):return np.genfromtxt(p,delimiter=',',names=True)
c=root/'control'
ga=root/'grain'
s=read(ga/'counts.csv')
a=read(c/'240/run286.csv');pr=read(c/'project240-286.csv')
w=read('outputs/sgs02/project240-0.csv')
v=np.r_[w['velocityRMS'],pr['velocityRMS'][pr['tick']>=19200]]
assert len(a)==315 and len(v)==4800 and len(s)==601
assert np.all(s['born']==s['live']+s['rest']+s['exit']) and s['live'][-1]==0
print('max relative error',a['rel'].max(),'pressure',pr['post'].max())
print('end',s[-1], 'peak live',s['live'].max(), 'peak strong',s['strong'].max())
print('trans min',s['transmission'].min(),'t',s['transmission'].argmin()/30)
print('recovery',s['transmission'][::30])
print('wind RMS',v[::240],v[-1])
with open(out/'Grain01-timeline.csv','w') as f:
 t=csv.writer(f);t.writerow(['s','velocity_rms','mean_dust_transmission','born','airborne','rest','out','bounce','pixels_over_10pct'])
 for i,r in enumerate(s):t.writerow([i/30,v[min(i*8,4799)],r['transmission'],*[int(r[u]) for u in ['born','live','rest','exit','bounce','strong']]])
e0=np.load('outputs/sgs02/10/events.npz');e1=np.load(c/'10/events.npz')
h=e1['t'].searchsorted(10000000,'right')
print('baseline',h,len(e0['t']))
for key in 'xytp':assert np.array_equal(e1[key][:len(e0['t'])],e0[key])
assert (e1['t'][len(e0['t']):h]==10000000).all()
for k in [0,300,360,420,480,540,600]:
 p=Path('outputs/sgs02') if k<=300 else c
 tau=np.load(p/'240'/f'{k:03}.npy',mmap_mode='r')[-1,0]
 print(k,'trans',np.exp(-tau).mean(),np.exp(-tau[regions['near']]).mean(),np.exp(-tau[regions['central']]).mean())
print('rgb end-start MAE',np.abs(np.load(ga/'rgb/199.npy')[-1].astype(float)-np.load(ga/'rgb/0.npy')[12]).mean())
