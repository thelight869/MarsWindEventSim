from grain_common import *
d=Path("outputs/retreat01")
target=out/'Retreat01-direction.csv'
# same observation masks, sampled every 1/10 second
def measure(base,i):
 p=base/'240'/f'{i:03}.npy'
 waitfile(p)
 v=np.exp(-np.load(p,mmap_mode='r')[-1,0])
 return np.array([v.mean(),v[:,:160].mean(),v[:,240:400].mean(),v[:,480:].mean()])
with open(d/'lag.csv','x') as f:
 print('s,old_mean,old_left,old_center,old_right,new_mean,new_left,new_center,new_right',file=f)
 for i in range(300,601,3):
    prev=root/'control' if i>300 else Path('outputs/sgs02')
    test=d if i>300 else prev
    v=measure(test,i)
    print(i/30,*measure(prev,i),*v,sep=',',file=f,flush=True)
import shutil
shutil.copyfile(d/'lag.csv',target)
s=np.loadtxt(target,delimiter=',',skiprows=1)
for j in [2,6]:
 for limit in [.5,.8,.95]:
    print(j,limit,[s[np.where(s[:,k]<limit)[0][-1]+1,0] if s[-1,k]>=limit else None for k in range(j,j+3)])
for path in [root/'control',d]:
 for i in range(360,601,15):
    c=np.load(path/f'slice{i}.npy').sum((1,2))
    print(path,i/30,np.round(c.reshape(8,-1).sum(1)*.125**3*8,1))
