from view99 import *
im=Image.new('RGB',(1430,840),'#0a1621');g=ImageDraw.Draw(im)
draw(g,(45,46),'退沙过程   /   世界坐标中的尘量分布',32,'white',True)
draw(g,(1380,46),'纵轴为时间，横轴为 x 方向位置',20,'#adc2d4',False,'rm')
def color(v):
 return cv.applyColorMap(np.uint8(np.clip(v,0,1)*255),cv.COLORMAP_INFERNO)[:,:,::-1]
for j,base in enumerate([Path('outputs/grain01/control'),Path('outputs/retreat01')]):
 l=74+j*708
 draw(g,(l,108),['Grain01    整体减淡','Retreat01    定向退沙'][j],22,['#d7e3ef','#77e5d4'][j],True)
 for k,i in enumerate(range(300,601,15)):
    v=np.load(base/f'slice{i}.npy').sum(2).mean(1)*.125
    y=142+k*25
    im.paste(Image.fromarray(color(v[None,:]/5)).resize((580,25)),(l,y))
    if k%2==0:draw(g,(l-9,y+12),f'{i//30} s',16,'#bfcede',False,'rm')
 for p in range(-40,41,20):
    draw(g,(l+290+p*7.25,692),str(p)+' m',17,'#d6e4ee',False,'mm')
draw(g,(74,748),'垂直光学厚度沿 y 方向抽样平均   ·   每行间隔 0.5 秒   ·   两版同一色标',19)
im.paste(Image.fromarray(color(np.linspace(0,1,390)[None,:])).resize((390,16)),(920,740))
draw(g,(898,748),'0',17);draw(g,(1320,748),'≥ 5',17)
draw(g,(74,797),'深色表示尘量较少。右图中低尘区从负 x 向正 x 扩展。',19,'#81dbd0')
im.save(out/'Retreat01-world.png');im.resize((715,420)).save('outputs/retreat01/world.png')
