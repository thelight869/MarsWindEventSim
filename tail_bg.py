from view99 import *
q=np.load('outputs/mvp01/background.npz')
s=np.load('outputs/mvp01/surface.npz')
z=q['depth'];m=s['material'];normal=s['normal']
assert np.array_equal(m==0,np.isinf(z))
a=cv.applyColorMap(np.uint8(255*np.clip(1-np.log(z/2.8)/np.log(120/2.8),0,1)),cv.COLORMAP_INFERNO)[:,:,::-1].copy()
a[m==0]=[16,31,44]
b=np.uint8(127.5*(1+np.clip(normal,-1,1)));b[m==0]=[16,31,44]
c=np.array([[16,31,44],[183,121,74],[72,211,185],[252,202,106]],'u1')[m]
im=Image.new('RGB',(1340,900),'#0a1621');g=ImageDraw.Draw(im)
for i,(p,title) in enumerate([(q['rgb'],'固定机位   /   静态 RGB'),(a,'轴向深度   /   近亮远暗，天空无交点'),(b,'表面法线   /   颜色表示朝向'),(c,'材质编号   /   棕色地形、青色主石、黄色碎石')]):
 x=20+i%2*660;y=65+i//2*424
 im.paste(Image.fromarray(p),(x,y));draw(g,(x,y-30),title,22,'#deedf2',True)
draw(g,(20,875),'MVP01    ·    640 × 360    ·    每像素 64 次颜色采样    ·    中心射线记录首个表面',18,'#97bbc9')
im.save(out/'Tail01-background.png');im.resize((670,450)).save('outputs/tail01/bg.png')
