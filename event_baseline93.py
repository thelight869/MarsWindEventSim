from export8 import np,cv
r=np.genfromtxt('outputs/volume84/real.csv',delimiter=',',names=True)
a=np.load('outputs/volume92r/gust_front/events.npz')
t,i,c=np.unique(a['t'],return_index=True,return_counts=True)
assert np.all(np.diff(a['t'].astype(float))>=0)
s=[]
for j,n in zip(i,c):
 m=np.zeros((194,346),np.uint8)
 m[(a['y'][j:j+n]*194./360).astype(int),(a['x'][j:j+n]*346./640).astype(int)]=1
 b=cv.connectedComponentsWithStats(m,connectivity=8)[2][1:,4]
 s.append([m.sum(),(b==1).sum()/m.sum(),b.max()/m.sum()])
print(len(np.unique(r['source'])),len(r),np.percentile(r['active'],[50,90,99,100]),np.percentile(np.array(s)[:,0],[50,90,99,100]))
for l,h in [(100,500),(500,1500),(1500,3000),(3000,6000),(6000,12000)]:
 for d in [np.array([r[k] for k in ['active','isolated','largest']]).T,np.array(s)]:
  x=d[(d[:,0]>=l)&(d[:,0]<h)]
  if len(x):print(l,len(x),np.round(np.median(x,0),5))
  else:print(l,0)
