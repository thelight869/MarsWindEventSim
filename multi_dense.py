from th01common import *
d=Path('outputs/light02')
roi=np.s_[:,25:105,256:384]
def slab(path,layer=False):
 return np.concatenate([(np.load(path/f'{i:03}.npy',mmap_mode='r')[:,2] if layer else np.load(path/f'g{i:03}.npy',mmap_mode='r'))[roi].copy() for i in range(205,220)])
old=slab(root.parent/'light01');new=slab(d)
extra=slab(d/'240',True)*(a.op.radiance@np.array([.2126,.7152,.0722],'f'))
for name,arr in [('Light01',old),('48 direct',new-extra),('Light02',new)]:
 z=np.log1p(arr.astype(float)*1e4)
 print(name,'mean',arr.mean(),'median log span',np.median(np.ptp(z,axis=0)),'spatial cv',np.mean(arr.std((1,2))/arr.mean((1,2))))
print('multi mean',extra.mean())
