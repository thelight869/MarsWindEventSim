from mstorm_view import *
from view99 import font
s=np.genfromtxt('outputs/wind01/probe.csv',delimiter=',',names=True)
assert len(s)==4800 and np.isfinite(s.view(float)).all()
assert np.allclose(s['time_s'],np.arange(4800)/240)
u,v,w=[s[k] for k in 'uvw']
speed=np.sqrt(u*u+v*v+w*w)
hor=np.hypot(u,v)
print('peak',speed.max(),speed.argmax()/240,'mean',speed.mean(),'end',speed[-1],'max residual changes',abs(s['delta_pre']).max(),abs(s['delta_post']).max())
np.savetxt(out/'Wind01.csv',np.c_[s['time_s'],u,v,w,hor,speed],delimiter=',',fmt='%.8f',header='time_s,vx_m_s,vy_m_s,vz_m_s,horizontal_m_s,speed_3d_m_s',comments='')
for l,h in zip([0,93,130,160,189,199,269,300],[93,130,160,189,199,269,300,600]):
 a=speed[8*l:8*h];print(l,h,a.mean(),a.max())
im=Image.new('RGB',(1280,640),'#0b1823');g=ImageDraw.Draw(im)
draw(g,(16,21),'Retreat01    /    RGB',20,'white',True)
draw(g,(657,21),'IEBCS   ±0.10     /     8.33 ms 全事件',19,'#91d9f3',True)
draw(g,(20,435),'W01   /   三维风速',21,'#87efcc',True)
draw(g,(20,539),'X  向右        Y  向前        Z  向上',17)
draw(g,(20,607),'单位 m/s    ·    240 Hz 采样',16,'#93b6c9')
draw(g,(440,432),'局地风速  (m/s)',18,'#91d9f3')
draw(g,(1250,432),'镜头前方 0.30 m    ·    离地约 1.72 m',16,'#adbfce',False,'rm')
top=max(10,int(np.ceil(speed.max()/5)*5));xs=np.rint(np.arange(4800)*800/4800+450).astype(int)
ys=np.rint(590-speed*130/top).astype(int)
for i in range(0,21,5):
 x=450+40*i;g.line((x,460,x,590),fill='#2b4355');draw(g,(x,611),str(i)+' s',15,'#b3c9de',False,'mm')
for a in [0,top/2,top]:
 y=590-130*a/top;g.line((450,y,1250,y),fill='#2b4355');draw(g,(437,y),f'{a:g}',15,'#b3c9de',False,'rm')
g.line(list(zip(xs.tolist(),ys.tolist())),fill='#63d9bd',width=2)
tpl=np.array(im)
src=cv.VideoCapture(str(out/'MVP-Storm-Retreat01-full.mp4'))
assert src.get(cv.CAP_PROP_FPS)==120
p=encoder('Wind01',1280,640)
for i in range(2400):
 ok,frame=src.read();assert ok
 pic=tpl.copy();pic[40:400]=frame[440:800,:,::-1]
 k=2*i+1
 text(pic,450,28,f'{k/240:7.3f} s')
 text(pic,1090,28,'120 FPS   /   1x')
 cv.putText(pic,f'{speed[k]:5.2f}',(14,507),cv.FONT_HERSHEY_DUPLEX,1.95,(249,252,253),3,cv.LINE_AA)
 text(pic,242,505,'m/s')
 for j,val in enumerate([u,v,w]):text(pic,17+110*j,576,f'{val[k]:+6.2f}')
 cv.line(pic,(xs[k],456),(xs[k],593),(247,194,113),1)
 cv.circle(pic,(xs[k],ys[k]),5,(255,197,112),-1,cv.LINE_AA)
 if i==int(speed.argmax()/2):Image.fromarray(pic).save(out/'Wind01.png')
 p.stdin.write(pic.tobytes())
assert not src.read()[0]
close(p)
