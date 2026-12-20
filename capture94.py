"""Native RTX acquisition. Never reuse a static background."""
from src import isaac_app as app
from src.inlet import plan_inlet
import numpy as np
import json,time

def capture(config,experiments,output,factory,backend,sensor_factory):
    output.mkdir(parents=True,exist_ok=False)
    config['hz']=240
    config['camera']['cache_static_background']=False
    config=plan_inlet(config,[180])
    scene=factory(config['camera'])
    try:
        scene.period=1/240
        lab=app.Lab(config,scene,42,sensor_factory(config['camera']))
        wind=(6.8,180,1)
        lab.warm_up(3,wind)
        assert not scene._background_frozen
        op=scene.aerosol
        original=op.composite
        def capture_light(rgb,hdr,depth,*args,**kwargs):
            scene.inputs=(rgb.copy(),hdr.copy(),depth.copy())
            return original(rgb,hdr,depth,*args,**kwargs)
        op.composite=capture_light
        app.write_json(output/'config.json',config)
        tic=time.monotonic()
        with (output/'clock.csv').open('w') as f:
            print('index,us,elapsed',file=f)
            for i in range(2401):
                t,_,_,_=lab.step(wind)
                assert t==round(i/240*1e6) and scene._static_background is None
                rgb,hdr,depth=scene.inputs
                v=lab.volume.v[...,0]
                u=-v.sum(0)/np.maximum((v!=0).sum(0),1)
                tmp=output/'writing.npz'
                np.savez(tmp,t=t,rgb=rgb,hdr=hdr,depth=depth,tau=op.tau,u=u)
                tmp.rename(output/f'{i:05d}.npz')
                print(i,t,round(time.monotonic()-tic,2),sep=',',file=f,flush=True)
    finally:
        scene.close()
app.batch=capture
app.main()
