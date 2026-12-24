from grain_common import *
sys.argv.append("control")
import sys
span=[(4,5),(8.5,9),(6.8,7.3),(0,10),(10,20),(0,20)]
data=[]
stats=[]
for name in ('control','grain'):
 sys.argv[1]=name
 e,t=get(10)
 data.append((e,t))
 print(name,len(e))
 for a0,b0 in span:
    l,h=t.searchsorted([a0*1e6,b0*1e6],'right')
    z=e[l:h];z=z[z['y']>=240]
    id=z['y'].astype(int)*640+z['x']
    order=id.argsort(kind='stable')
    zz=z[order];dt=np.diff(zz['t'])
    paired=(np.diff(id[order])==0)&(dt>0)&(dt<=2000)&(zz['p'][:-1]<0)&(zz['p'][1:]>0)
    row=[name,a0,b0,len(z),int(paired.sum())]
    print(row,flush=True);stats.append(row)
with open(out/'Grain01-pairs.csv','w') as f:
 w=csv.writer(f);w.writerow(['name','start_s','end_s','near_events','near_off_on_0_to_2ms']);w.writerows(stats)
# Consecutive 2ms bins played at 30 windows per second for an additional inspection clip.
p=encoder('Grain01-detail',1280,620)
tpl=Image.new('RGB',(1280,620),'#0c1720')
g=ImageDraw.Draw(tpl)
for r,label in enumerate(['SGS02    原始连续尘场','Grain01    连续尘场 + 沙粒']):
 draw(g,(15,22+280*r),label,19,'#b7ede4',True)
draw(g,(15,591),'底部 120 行   ·   事件 2× 放大   ·   每窗 2 ms，重复 4 帧   ·   120 FPS    0.06×   ·   红 ON    青 OFF',18)
tpl=np.array(tpl)
for left,right in [(4000000,5000000),(8500000,9000000)]:
 for ts in range(left+2000,right+1,2000):
    pic=tpl.copy()
    for r,(e,t) in enumerate(data):
        l,h=t.searchsorted([ts-2000,ts],'right')
        v=e[l:h];v=v[v['y']>=240].copy();v['y']-=240
        rgb=event_image(v,(120,640))
        pic[40+280*r:280+280*r]=cv.resize(rgb,(1280,240),interpolation=cv.INTER_NEAREST)
        text(pic,560,28+280*r,f'{(ts-1000)/1e6:6.3f} s')
        text(pic,1050,28+280*r,f'{len(v):6d} ev')
    for _ in range(4):p.stdin.write(pic.tobytes())
close(p)
