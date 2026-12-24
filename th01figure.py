from th01common import *
def figure():
 W=1800;im=Image.new('RGB',(W,1050),'#0c1720');g=ImageDraw.Draw(im)
 draw(g,(22,38),'阈值降低后，哪些位置新增了事件？',30,'white',True)
 draw(g,(W-26,38),'MVP 01    /    IEBCS     •     240 Hz 风场     /     1920 Hz 光学',18,'#a4c6d8',False,'rm')
 colors=['#b3c9dc','#92deed','#87efc0','#ffce86','#ff9580']
 for i,t in enumerate(['RGB  丨  时间中点']+[f'±{c/100:.2f}' for c in codes]):
    draw(g,(150+300*i,96),t,23,(['white']+colors)[i],True,'mm')
 cfg=[('near','近景地面   /   底部 120 行','gust'),('rock','主岩石   /   表面','gust'),('ring','主岩石   /   外侧 15 像素','gust'),('central','浓尘   /   画面中央偏上','dense')]
 rows=[]
 for k,(r,label,period) in enumerate(cfg):
    mask=regions[r];L,H=periods[period];yy=143+k*210
    draw(g,(21,yy),label,19,'white',True)
    draw(g,(410,yy),f'{L/1e6:.1f} – {H/1e6:.1f} s',18,'#9dbbca')
    g.line((570,yy,W-24,yy),fill='#294352')
    box=np.s_[240:360,:] if r=='near' else np.s_[25:105,256:384] if r=='central' else np.s_[164:260,301:425]
    photo0=photo(240,round((L+H)*1920/2e6))[box].copy();photo0[~mask[box]]//=4
    def put(a,i):
        z=Image.fromarray(a)
        scale=min(280/z.width,120/z.height)
        size=(round(z.width*scale),round(z.height*scale))
        im.paste(z.resize(size,Image.Resampling.NEAREST if scale>=1 else Image.Resampling.BOX),(150+300*i-size[0]//2,yy+80-size[1]//2))
    put(photo0,0)
    draw(g,(150,yy+163),f'{mask.sum():,} 像素',17,'#b3c9dc',False,'mm')
    rows.append((mask,L,H,box,yy))
 for i,c in enumerate(codes,1):
    e,t=get(c)
    for mask,L,H,box,yy in rows:
        l,h=t.searchsorted([L,H],side='right');q=e[l:h]
        a=np.bincount(q['y'].astype(int)*640+q['x'],minlength=360*640).reshape(360,640)*mask
        palette=np.array([[21,37,49],[50,138,178],[71,211,201],[255,206,91],[255,122,68],[255,247,225]],'u1')
        pic=palette[np.digitize(a,[1,2,4,8,16])];pic[~mask]=[7,15,22];put(pic[box],i)
        draw(g,(150+300*i,yy+163),f'{a.sum():,}  丨  {100*(a>0).sum()/mask.sum():.1f}%',18,colors[i-1],True,'mm')
 draw(g,(20,994),'每像素累计事件数',17)
 for i,label in enumerate(['0','1','2–3','4–7','8–15','16+']):
    left=200+102*i;g.rectangle((left,984,left+20,1004),fill=tuple(map(int,palette[i])));draw(g,(left+28,994),label,16)
 draw(g,(892,994),'图下数字为区域总事件数与触发过的像素占比。各组使用同一色标。',17)
 draw(g,(20,1027),'统计整段时间内的两种极性，重复触发计入总数。跨时段累计图只看位置分布，粘连请看单窗视频。',16,'#aac1d1')
 im.save(out/'TH-regions.png')
if __name__=='__main__':figure()
