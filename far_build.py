from pathlib import Path
import sys,json,math
axis=int(sys.argv[1]);edge=float(sys.argv[2]);tag=sys.argv[3]
assert axis in (0,1)
edge=math.ceil(edge*8)/8
base=Path('outputs')/tag
base.mkdir()
(base/'rgb').mkdir()
(base/'config.json').write_text(json.dumps(dict(axis=axis,edge=edge,seed=42,grain_seed=43,parent='Retreat01',ramp_m=2)))
s=Path('retreat_run.py').read_text().replace('outputs/retreat01',str(base))
s=s.replace('b=Transport(',f'''class Far(Transport):
 def fraction(self,q):
    a=((q-{edge})/2).clamp(0,1)
    return a*a*(3-2*a)
 def environment(self,x):
    return super().environment(x)*self.fraction(x[...,{axis}])
 def supply(self,axis,end,strength):
    v=super().supply(axis,end,strength)
    return v*self.fraction(self.xyz.view(*self.c.shape,3).select(axis,end)[...,{axis}])
b=Far(''')
s=s.replace('b.index=dev',f'''source=b.fraction(b.xyz.view(*b.c.shape,3)[:,:,0,{axis}])
b.erodible &= source>0
b.bed*=source
print('source edge',{edge},'first cell',b.xyz.view(*b.c.shape,3)[:,:,0,{axis}][b.erodible].min().item())
b.index=dev''')
s=s.replace('b.external=True;b.init_exterior()', '''b.external=True;b.init_exterior()
assert not b.c[source==0].any()
print("initial",b.initial,flush=True)''')
s=s.replace("T.load('outputs/sgs02/pair240.pt'","T.load(ck")
s=s[:s.index('    if i<=300:')]+'    save(r,i,data)\n    assert not w.bed[source==0].any()\n'+s[s.index('    if i%3==0:'):]
s=s.replace('if i%60==0 and i>=360:', 'if i%60==0:')
s=s.replace("anchors=state['anchors']","anchors=state['anchors']").replace("exchange_net=0.","exchange_net=state_net if resume else 0.").replace("if resume:del state","if resume:state_net=state['net'];del state").replace("s.update(anchors=anchors,i=i)","s.update(anchors=anchors,i=i,net=float(exchange_net))").replace("base/'exchange.csv'","base/f'exchange{start}.csv'")
Path(tag+'_run.py').write_text(s)
grain=Path('grain.cpp').read_text().replace('    g.push_back', '    g.push_back')
grain=grain.replace('float d=.00045f',f"if({'xy'[axis]}<{edge}f||rand01()>=smooth(({'xy'[axis]}-{edge}f)/2))continue;\n    float d=.00045f")
assert '>=smooth(' in grain
Path(tag+'.cpp').write_text(grain)
Path(tag+'_launch.sh').write_text(Path('retreat_launch.sh').read_text().replace('retreat01',tag).replace('retreat_run',tag+'_run').replace(' --resume',''))
