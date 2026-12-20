from regional_replay92 import *
from src.events import srgb_to_linear
import time,hashlib
src=Path('outputs/native94')
out=Path('outputs/event94')
out.mkdir(exist_ok=True)
(out/'rgb').mkdir(exist_ok=True)
def wait(p):
    for _ in range(360):
        if p.is_file():return
        time.sleep(1)
    raise TimeoutError(p)
wait(src/'00000.npz')
cfg=json.loads((src/'config.json').read_text(encoding='utf-8-sig'))
assert cfg['hz']==240 and not cfg['camera']['cache_static_background']
cam=cfg['camera']
op=AerosolOptics(cam,cam['aerosol'])
sensors={h:EvisSensor(.24) for h in [30,120,240]}
raw={h:[] for h in sensors}
with (out/'frames.csv').open('w') as f:
    print('frame,t_us,rgb_hash,local_mean,regional_mean,n30,n120,n240',file=f)
    for i in range(2401):
        path=src/f'{i:05d}.npz'
        wait(path)
        with np.load(path) as b:
            t=int(b['t'])
            assert t==round(i*1e6/240)
            depth=b['depth']
            if i==0:
                layer=Regional(op,depth)
            layer.depth=np.where((depth>0)&np.isfinite(depth),depth,100)
            u=gaussian_filter(b['u'],(.7,.65)).astype('f')
            reg=layer.integrate(u/240 if i else 0)
            local=b['tau']
            tau=.65*local+reg
            assert np.isfinite(tau).all()
            op.opacity=lambda *args:-np.expm1(-tau)
            rgb,_=op.composite(b['rgb'],b['hdr'],depth,[1],None)
        Image.fromarray(rgb).save(out/'rgb'/f'{i:05d}.png',compress_level=1)
        linear=srgb_to_linear(rgb)
        counts=[]
        for h,s in sensors.items():
            if i%(240//h)==0:
                raw[h].append(s.sample(linear,t))
                counts.append(len(raw[h][-1]))
            else:counts.append('')
        print(i,t,hashlib.sha256(rgb.tobytes()).hexdigest(),local.mean(),reg.mean(),*counts,sep=',',file=f,flush=True)
for h,q in raw.items():
    assert len(q)==10*h+1
    e=np.concatenate(q)
    np.savez_compressed(out/f'sim{h}.npz',**{k:e[k] for k in 'xytp'})
    print(h,len(e))
