from screen9 import *
opts.clear()
for i,(tilt,onset,inner,outer,grad,center,width) in enumerate([
(.09,1.02,1.8,0,.44,1,1.4),(.07,1.3,1.9,-.1,.5,.5,1),
(.12,1.25,2.1,-.25,.58,2,1.2),(.06,1.2,2.45,0,.2,.7,1.4),
(.12,1.45,1.85,-.3,.38,0,1),(.01,1.15,2.45,0,.58,1,1.3)]):
 opts[str(i)]=dict(base,tilt=tilt,onset=onset,ramp=.65,front_profile=dict(center=center,width=width,inner_delay=inner,outer_delay=outer,gradient=grad,peak=.82,sigma=.45,tail=1,amplitude=.22,bed_load=0))
totals=budget(opts)
for k,v in opts.items():v['extinction']=.355*668.521158454827/totals[k]
(out/'flank.json').write_text(json.dumps(opts,indent=2))
run()
