from cross95 import *
from export8 import ff,ImageDraw
w=ff.write_frames(str(out/'cross.mp4'),(1384,878),fps=30,codec='libx264',quality=9,macro_block_size=1)
w.send(None)
for p in sorted(out.glob('1???.npz')):
    a=np.load(p)
    stop=min(a['T'][-1],a['V'][-1])
    edges=np.rint(np.arange(int(stop*30/1e6)+1)*1e6/30)
    streams={}
    for k in 'ABCDE':
        b=np.load(out/(p.stem+k+'.npz'))
        streams[k]=(b['t'].searchsorted(edges,side='right'),b['x'],b['y'],b['p'])
    pics=[a['sim'],a['aps']]
    for i,t in enumerate(edges[1:]):
        frame=Image.new('RGB',(1384,878),(19,23,29))
        draw=ImageDraw.Draw(frame)
        for row,(stamp,labels) in enumerate([('V','AC'),('T','BDE')]):
            y=439*row
            j=a[stamp].searchsorted(t,side='right')-1
            text=f'SIM   RGB   {a["ids"][j]/240:.3f} s' if not row else f'REAL   APS   {p.stem}    {t/1e6:.3f} s'
            draw.text((12,y+12),text,fill='#ffdfac' if not row else '#a2e5f8',font_size=20)
            frame.paste(Image.fromarray(pics[row][j]).resize((692,388)),(0,y+42))
            for col,k in enumerate(labels):
                idx,x,yy,pol=streams[k];l,r=idx[i:i+2]
                m=np.full((194,346,3),14,'uint8')
                np.maximum.at(m,(yy[l:r],x[l:r]),np.where((pol[l:r]>0)[:,None],[255,16,16],[16,180,255]).astype('uint8'))
                name={'A':'EVIS','B':'EVIS','C':'IEBCS','D':'IEBCS','E':'AEDAT4'}[k]
                xx=692+346*(col%2);dy=y+214*(col//2)
                draw.text((xx+8,dy+3),f'{k}   {name}    {r-l:,} events',fill='white',font_size=15)
                frame.paste(Image.fromarray(m),(xx,dy+20))
        draw.multiline_text((710,278),'33.33 ms per window\nON  red       OFF  cyan\nIndependent scenes',fill='#c0cada',font_size=19,spacing=10)
        draw.multiline_text((1050,710),'E   Recorded events\nSame camera as APS',fill='#a2e5f8',font_size=18,spacing=9)
        w.send(np.asarray(frame).tobytes())
w.close()
reader=ff.read_frames(str(out/'cross.mp4'))
print(next(reader)['size'],sum(1 for _ in reader))
