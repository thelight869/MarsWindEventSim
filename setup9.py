from sweep9 import *
cfg=dict(base,ramp=.86,front_profile=dict(center=3.5,width=1.6,inner_delay=.25,outer_delay=.39,gradient=.18,peak=.96,sigma=.48,tail=.65,amplitude=1.45,bed_load=.5))
cfg['extinction']*=668.521158454827/budget({'new':cfg})['new']
c.update(volume=cfg,save_volume_every=15)
Path('configs/volume9.json').write_text(json.dumps(c,indent=2))
print(cfg,flush=True)
