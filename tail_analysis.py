from view99 import *
import csv
base=Path('outputs/tail01')
old=Path('outputs/retreat01')
read=lambda f:np.genfromtxt(f,delimiter=',',names=True)
P,Q=[read(d/'project240-286.csv') for d in (base,old)]
assert len(P)==2520 and np.array_equal(P['velocityRMS'],Q['velocityRMS'])
A,B=[read(d/'240/run286.csv')[14:] for d in (base,old)]
assert len(A)==301 and np.allclose(A['added'],B['added']) and np.array_equal(A['bed'],B['bed'])
print('max residual',A['rel'].max(),P['post'].max())
print('supply end',10+np.nonzero(np.diff(A['bed']))[0][-1]/30+1/30)
T=np.load(base/'old.npy')
U=np.array([np.exp(-np.load(base/'240'/f'{i:03}.npy')[0]).reshape(360,8,80).mean((0,2)) for i in range(300,601)])
assert np.max(abs(T[0]-U[0]))<1e-5
air=P['velocityRMS'][119::8]
exchange=read(old/'exchange.csv')['net_removed'][14:]
with (out/'Tail01-control.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['s','field_rms','bed_release_cumulative','input_cumulative','old_inventory','control_inventory','old_prescribed_net_removal','old_mean_T','control_mean_T',*[f'{tag}_band_{i}' for tag in ('old','control') for i in range(1,9)]])
 for j in range(len(U)):
    row=[10+j/30,air[j],A['bed'][j],A['added'][j],B['mass'][j],A['mass'][j],exchange[j],T[j].mean(),U[j].mean()]
    if j%30==0:print(np.round(row,5))
    w.writerow([*row,*T[j],*U[j]])
print('control final bands',U[-1])
print('net',A['mass'][0],A['added'][-1]-A['added'][0],A['lost'][-1]-A['lost'][0],A['mass'][-1])
im=Image.new('RGB',(1460,934),'#0c1721');g=ImageDraw.Draw(im)
draw(g,(58,48),'退沙速度   /   去掉预设空气交换后，风沙怎样退出？',32,'white',True)
draw(g,(58,97),'相同风场、供沙、沉降与地形   ·   画面从左至右等分八带   ·   颜色越亮，透射率越高',21,'#acc1cb')
for i,v in enumerate([T,U]):
 l=100+694*i
 draw(g,(l,152),['Retreat01    预设前沿','Tail01    仅输运、沉降与边界通量'][i],22,['#ffca83','#82e6d3'][i],True)
 h=cv.applyColorMap(np.rint(v*255).astype('u1'),cv.COLORMAP_INFERNO)[:,:,::-1]
 im.paste(Image.fromarray(h).resize((560,340),0),(l,180))
 for k in range(6):
    draw(g,(l-10,182+k*67),f'{10+2*k} s',17,'#c1ced8',False,'rm')
 for k in range(8):
    draw(g,(l+35+70*k,541),['左 1','2','3','4','5','6','7','右 8'][k],17,'#c1ced8',False,'mm')
draw(g,(100,595),'全画面平均透射率',21,'white',True)
for k in range(6):
 x=100+250*k
 g.line((x,635,x,855),fill='#304353')
 draw(g,(x,880),f'{10+2*k} s',18,'#c1ced8',False,'mm')
for k in range(5):
 y=855-55*k
 g.line((100,y,1350,y),fill='#304353')
 draw(g,(90,y),f'{k*25}%',16,'#c1ced8',False,'rm')
for v,col,name in [(T,'#ffca83','Retreat01'),(U,'#82e6d3','Tail01')]:
 g.line([(100+1250*j/300,855-220*q) for j,q in enumerate(v.mean(1))],fill=col,width=4)
 draw(g,(1358,855-220*v[-1].mean()),f'{v[-1].mean():.1%}',19,col,True)
im.save(out/'Tail01-control.png');im.resize((730,467)).save(base/'plot.png')
