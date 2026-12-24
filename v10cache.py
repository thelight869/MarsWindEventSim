from v10common import *
d=base/'ms';d.mkdir(exist_ok=True)
for i in range(100):
 p=d/f'{i}.npy'
 if p.exists():continue
 arr=np.stack([photo(960,round(t*1.92)) for t in range(i*100+1,i*100+101)])
 np.save(d/'part.npy',arr);(d/'part.npy').replace(p)
 if i%5==4:print(i,flush=True)
