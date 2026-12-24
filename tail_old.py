from pathlib import Path
import numpy as np
d=Path('outputs/retreat01')
a=[]
for i in range(300,601):
 path=Path('outputs/sgs02') if i==300 else d
 t=np.load(path/'240'/f'{i:03}.npy',mmap_mode='r')[-1,0]
 a.append(np.exp(-t).reshape(360,8,80).mean((0,2)))
a=np.array(a)
np.save('outputs/tail01/old.npy',a)
for f in [.2,.5,.8,.95]:
 print(f,(10+np.argmax(a>=f,axis=0)/30).round(2))
print('peak rate 0.5s',((a[15:]-a[:-15])*2).max(0))
print('3/4',(a[:,:6].mean(1)[::15]).round(2))
print('1/4',(a[:,6:].mean(1)[::15]).round(2))
