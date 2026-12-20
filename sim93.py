from regional_replay92 import *
import time
out=Path('outputs/event93');out.mkdir(exist_ok=True)
d=folder('92')
bg=np.load(d/'background.npz')
cam=json.load(open(d/'camera_config.json',encoding='utf-8-sig'))
op=AerosolOptics(cam,cam['aerosol'])
op.set_view(bg['eye'],bg['basis'])
rgb,hdr,depth=bg['rgb'],bg['hdr'],bg['depth']
layer=Regional(op,depth)
sensors={f:EvisSensor(.24) for f in [30,120,240]}
raw={f:[] for f in sensors}
start=time.time()
for i in range(301):
    if i%3==0:
        v=volume('92',i)[1][...,0]
        u=gaussian_filter(-v.sum(0)/np.maximum((v!=0).sum(0),1),(.7,.65)).astype('f')
    end=np.load(d/'optical_depth'/f'{i:06d}.npy').astype('f')
    before=layer.travel.copy()
    for j in (range(1,9) if i else [8]):
        n=i*8+j-8
        layer.travel[:]=before
        reg=layer.integrate((u/30)*(j/8) if i else 0)
        tau=.65*(end if j==8 else prev+(end-prev)*(j/8))+reg
        if j==8:
            assert np.array_equal(tau.astype('f2'),np.load(folder('92r')/'optical_depth'/f'{i:06d}.npy')),i
        op.opacity=lambda *args:-np.expm1(-tau)
        _,linear=op.composite(rgb,hdr.copy(),depth,[1],None)
        for f,s in sensors.items():
            if n%(240//f)==0:raw[f].append(s.sample(linear,round(n*1e6/240)))
    prev=end
    if i%30==0:print(i,round(time.time()-start,1),flush=True)
for f in raw:
    a=np.concatenate(raw[f])
    np.savez_compressed(out/f'sim{f}.npz',**{k:a[k] for k in 'xytp'})
    print(f,len(a))
    if f==30:
        original=np.load(folder('92r')/'events.npz')
        print('baseline equality', [np.array_equal(a[k],original[k]) for k in 'xytp'])
