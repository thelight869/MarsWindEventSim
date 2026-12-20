from screen9 import *
opts.clear()
for i,(inner,outer,load,grad,amp,center) in enumerate([
(-.75,.32,.86,-.12,1.25,4),(-1,.36,.95,-.2,4,4),(-.8,.3,.8,-.3,3,2.5),
(-.9,.32,.9,-.15,2.2,3),(-.7,.25,.8,-.2,1.2,3),(-1,.2,.95,-.15,2.4,2)]):
 opts[str(i)]=dict(base,ramp=.75,front_profile=dict(center=center,width=1.6,inner_delay=inner,outer_delay=outer,gradient=grad,peak=.96,sigma=.53,tail=.65,amplitude=amp,bed_load=load))
totals=budget(opts)
for k,v in opts.items():v['extinction']=.355*668.521158454827/totals[k]
(out/'layered.json').write_text(json.dumps(opts,indent=2))
run()
