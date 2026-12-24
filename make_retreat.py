s=open('calm_run.py').read().replace('calm_profile','retreat_profile').replace('outputs/grain01/control','outputs/retreat01')
s=s.replace('import math','''import math
# Fixed, gently corrugated atmospheric interface. Upper levels mix first.
xx=T.arange(640,device='cuda')[:,None,None]*.125-39.9375
yy=T.arange(320,device='cuda')[None,:,None]*.125-9.9375
zz=T.arange(96,device='cuda')[None,None,:]*.125-1.9375
height=(zz-sgsbed[:,:,None]).clamp_min(0)
arrival=xx+.095*(yy-5)-.65*height+1.45*T.sin(.54*yy+.24*xx+.65*zz)+.93*T.sin(.86*xx-.93*yy+.9*zz)+.5*T.sin(1.6*zz+1.25*xx+.71*yy)
mix=(.74+.26*(height/2).clamp(0,1))*(1+.15*T.sin(1.55*yy+.55*xx-.6*zz))
del height
def local_exchange(t):
 m=((cp.front(t)-arrival)/5+.5).clamp(0,1)
 return -T.expm1(-m*m*(3-2*m)*mix*cp.exchange(t)/1920)
''')
s=s.replace('sgsbed,(tick+4)/1920','sgsbed,cp.advtime((tick+4)/1920)')
s=s.replace('if tick%period==0:refresh(tick)','''if tick%period==0:
        refresh(tick)
        if tick>=19200:weight=local_exchange((tick+4)/1920)''').replace('            weight=-math.expm1(-cp.exchange(w.time)*h)','')
s=s.replace('    if i%15==0:np.save','''    if i%3==0:
        np.save(base/f"column{i}.npy",w.c.sum(2).cpu().numpy()*.125)
    if i%15==0:np.save''')
open('retreat_run.py','w').write(s)
