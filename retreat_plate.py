from grain_common import *
d=Path('outputs/retreat01')
im=Image.new('RGB',(1352,1282),'#0b1720');g=ImageDraw.Draw(im)
draw(g,(25,36),'退沙方向    /    同时刻 RGB 对照',27,'white',True)
draw(g,(1325,36),'左、中、右为各区域的平均直射透射率',18,'#aed3e1',False,'rm')
data=np.loadtxt(d/'lag.csv',delimiter=',',skiprows=1)
for j,t in enumerate([13.5,14.6,16.0]):
 for c,path in enumerate((root/'grain',d)):
    x0=24+c*664;y0=104+j*400
    block=np.load(path/'rgb'/f'{int(round(t*10))}.npy',mmap_mode='r')
    im.paste(Image.fromarray(block[12]),(x0,y0))
    u=data[round((t-10)*10),2+c*4:5+c*4]
    col=['#d4dae4','#81e6d2'][c]
    draw(g,(x0,y0-21),['旧版  Grain01','新版  Retreat01'][c]+f'     {t:.1f} s',19,col,True)
    draw(g,(x0+634,y0-21),'    '.join(f'{n:.0%}' for n in u),19,col,True,'rm')
im.save(out/'Retreat01-compare.jpg',quality=95)
im.resize((676,641)).save(d/'plate.png')
