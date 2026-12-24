from base98 import *
import torch,sys
d=root/sys.argv[1]
v=make(.25)
for t in (150,270):
    for _ in range(200):
        if (d/f'step{t}.pt').exists() and (d/f'{t+1:03}.npy').exists():break
        time.sleep(1)
    data=torch.load(d/f'step{t}.pt',map_location='cpu')
    for k in ['bed','activity','active','pressure','c']:setattr(v,k,data[k].numpy().copy())
    v.time=data['time'];v.last=-1
    v.loads={k:a.numpy().copy() for k,a in data['loads'].items()}
    v.added,v.lost,v.bed_emitted=data['budget'].tolist()
    a=time.perf_counter()
    v.step(1/30,6.8,180,1)
    sec=time.perf_counter()-a
    b=np.load(d/f'{t+1:03}.npy')
    print(t+1,sec,abs(v.c-b).max(),int((~np.isclose(v.c,b,rtol=1e-5,atol=1e-6)).sum()),flush=True)
    np.testing.assert_allclose(v.c,b,rtol=1e-5,atol=1e-6)
