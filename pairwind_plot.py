from view99 import *
from probe_points import agl
s=np.loadtxt('outputs/pairwind/probe.csv',skiprows=1,delimiter=',')
ref=np.loadtxt('outputs/wind01/probe.csv',skiprows=1,delimiter=',')
assert s.shape==(4800,11) and np.array_equal(s[:,:4],ref[:,:4]) and np.all(s[:,-2:]==0)
t=s[:,0];assert np.allclose(t,np.arange(4800)/240)
wind=np.stack([np.linalg.norm(s[:,i:i+3],axis=1) for i in [1,4]],axis=1)
one=wind.reshape(20,240,2).mean(1)
print('agl',agl,'peaks',wind.max(0),wind.argmax(0)/240,'mean',wind.mean(0))
print('at seconds',wind[::240]);print('means',one)
for l,h in zip([0,93,130,160,189,199,269,300],[93,130,160,189,199,269,300,600]):print(l,h,wind[8*l:8*h].mean(0))
np.savetxt(out/'PairWind-240Hz.csv',np.c_[s[:,:7],wind],delimiter=',',header='time_s,near_vx,near_vy,near_vz,far_vx,far_vy,far_vz,near_speed_m_s,far_speed_m_s',comments='',fmt='%.8f')
np.savetxt(out/'PairWind-1s.csv',np.c_[np.arange(20),np.arange(1,21),one,one[:,0]-one[:,1]],delimiter=',',header='start_s,end_s,near_mean_speed_m_s,far_mean_speed_m_s,near_minus_far_m_s',comments='',fmt='%.6f')
dust=np.loadtxt(out/'PairWind-dust.csv',skiprows=1,delimiter=',')
im=Image.new('RGB',(1420,854),'#0b1721');g=ImageDraw.Draw(im)
draw(g,(60,48),'Far01    /    两个测点，同一时钟',31,'white',True)
colors=['#74e4cd','#ffba73']
for j,l in enumerate(['W01   镜头前 0.30 m','W02   镜头前 25 m']):draw(g,(830+j*295,48),l,21,colors[j],True)
for panel,(tx,vals,title,lim) in enumerate([(t,wind,'三维风速   ·   m/s   ·   240 Hz',20),(dust[:,0],dust[:,1:],'局部悬尘消光系数   ·   1/m   ·   2 Hz',.32)]):
 top=149+panel*338
 draw(g,(57,top-34),title,22,'#e3eff7',True)
 for j in range(11):
    x=111+j*124;g.line((x,top,x,top+244),fill='#2c404e')
    draw(g,(x,top+267),f'{j*2} s',17,'#b4c8d8',False,'mm')
 for j in range(5):
    y=top+244-61*j;g.line((111,y,1351,y),fill='#2c404e')
    draw(g,(92,y),f'{lim*j/4:g}',17,'#b4c8d8',False,'rm')
 for k in [1,0]:
    pts=[(111+62*x,top+244-244*y/lim) for x,y in zip(tx,vals[:,k])]
    g.line(pts,fill=colors[k],width=3)
    if panel:
        for x,y in pts:g.ellipse((x-3,y-3,x+3,y+3),fill=colors[k])
draw(g,(57,813),'两点离地均约 1.72 m    ·    消光系数来自连续尘场切片插值，尚未标定 TSP 质量浓度。',19,'#b4c8d8')
im.save(out/'PairWind.png');im.resize((710,427)).save('outputs/pairwind/plot.png')
