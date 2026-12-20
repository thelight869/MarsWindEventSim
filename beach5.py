from motion4 import *
x,t,u=data('beach')
g=np.array([cv.cvtColor(a,cv.COLOR_BGR2GRAY) for a in x],np.float32)
# Estimate camera translation from the fixed ridge and remove it.
fixed=g[0,40:98,145:320]
def register(a):
 _,q,_,(x,y)=cv.minMaxLoc(cv.matchTemplate(a[22:116,126:339],fixed,cv.TM_CCOEFF_NORMED))
 return np.roll(a,(18-y,19-x),(0,1)),q
a,q=zip(*(register(a) for a in g))
a=np.array(a)
print('alignment',np.percentile(q,[10,50,90]))
for y in [30,108,145]:
 z=a[:,y:y+30,45:305].copy()
 z-=z.mean((1,2),keepdims=True)
 r=z[5:-5]-(z[:-10]+z[10:])/2
 # isolate broad dust texture
 r=np.array([cv.GaussianBlur(b,(9,9),2) for b in r])
 rms=np.std(r,(1,2))
 print(y,np.percentile(rms,[10,50,90]),np.corrcoef(rms[:-1],rms[1:])[0,1])
 np.savetxt(out/f'beach-{y}.csv',np.c_[t[5:-5],rms],delimiter=',',header='time,rms',comments='')
