from exact96 import *
border=lo+size*h
ends=np.where(rays>0,border,lo)
assert np.all(op.eye>=lo) and np.all(op.eye<border)
expected=np.minimum(limit,((ends-op.eye)/rays).min(1))*np.linalg.norm(rays,axis=1)
assert np.allclose(np.asarray(mat.sum(1)).ravel(),expected,atol=1e-6)
groups=['base','fineZ','fineXY','fineBoth']
errs=[]
for i in range(0,301,3):
 with np.load(d/'volume'/f'{i:06d}.npz') as rec:
    assert np.array_equal(rec['lower'],lo) and rec['cell']==h and np.array_equal(rec['extinction'].shape,size)
    truth=(mat@rec['extinction'].ravel()).reshape(y.shape)
 for name in groups:
    p=out/name/f'{i:03d}.npy'
    for _ in range(600):
        if p.exists() and p.stat().st_size==921728:break
        time.sleep(1)
    err=np.abs(np.load(p)[sl]-truth)
    errs.append([i,name,err.mean(),err.max(),np.sum(err),np.sum(truth)])
save('ray_error','frame group mae max_abs abs_sum truth_sum',errs)
for name in groups:
 z=np.array([row[2:] for row in errs if row[1]==name])
 print(name,z[:,2].sum()/z[:,3].sum(),z[:,1].max())
for _ in range(120):
 if len(list(csv.DictReader(open(out/'optics.csv'))))==400:break
 time.sleep(1)
a=np.genfromtxt(out/'optics.csv',delimiter=',',names=True,encoding='utf8',dtype=None)
phase=np.genfromtxt('docs/storm-reference/phase-frames.csv',names=True,delimiter=',')['phase'][np.rint(np.arange(1,101)*1.62).astype(int)]
rows=[]
for name in groups:
 b=a[a['group']==name]
 assert np.array_equal(b['frame'],np.arange(3,301,3))
 for k in range(8):
    z=b[phase==k] if k else b[b['frame']>60]
    rows.append([name,k,len(z),*[np.nanmedian(z[s]) if np.isfinite(z[s]).any() else np.nan for s in a.dtype.names[2:]]])
save('phases','group phase n '+' '.join(a.dtype.names[2:]),rows)
