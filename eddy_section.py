from view99 import *
im=Image.new('RGB',(1420,896),'#0b1721');g=ImageDraw.Draw(im)
draw(g,(58,45),'三维风沙体   /   世界坐标垂直剖面',30,'white',True)
draw(g,(1355,45),'t = 9.50 s      ·      y = 5.0625 m      ·      0.125 m 网格',21,'#acc0cf',False,'rm')
def cm(a):
 return cv.applyColorMap(np.uint8(np.clip(a,0,1)*255),cv.COLORMAP_INFERNO)[:,:,::-1]
for j,s in enumerate(['light02','sgs01','sgs02']):
 a=np.load('outputs/sgs02/'+s+'-section.npy')
 y=119+j*240
 draw(g,(70,y-22),['Light02    原始输运','SGS01    弱扰动','SGS02    强扰动'][j],21,'#abebdf',True)
 im.paste(Image.fromarray(cm(a.T[::-1]/.6)).resize((1280,192),0),(70,y))
 for z in [0,4,8]:draw(g,(60,y+(10-z)*16),str(z),16,'#bacedb',False,'rm')
 for x in range(-40,41,10):
    k=70+(40+x)*16
    g.line((k,y+192,k,y+197),fill='#bacedb')
    if j==2:draw(g,(k,y+212),str(x),16,'#bacedb',False,'mm')
draw(g,(70,857),'横轴 x (m)    ·    纵轴 z (m)    ·    线性消光系数 (1/m)    ·    超过 0.6 同色显示',19)
im.paste(Image.fromarray(cm(np.linspace(0,1,450)[None,:])).resize((450,14)),(865,851))
draw(g,(843,856),'0',17);draw(g,(1326,856),'0.6',17)
im.save(out/'SGS02-section.png')
