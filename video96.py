from export8 import *
import time,csv
d=Path('outputs/event96')
groups=['base','fineZ','fineXY','fineBoth']
for _ in range(900):
    if (d/'optics.csv').exists() and len(list(csv.DictReader(open(d/'optics.csv'))))==400:break
    time.sleep(1)
else:raise RuntimeError('missing groups')
a=np.genfromtxt(d/'optics.csv',names=True,dtype=None,delimiter=',',encoding='utf8')
labels=['A   Original    |    2 px    0.168 m','B   Finer depth    |    2 px    0.084 m','C   Full image    |    1 px    0.168 m','D   Both    |    1 px    0.084 m']
w=ff.write_frames(str(d/'rgb-events.mp4'),(1038,1296),fps=10,codec='libx264',quality=9,macro_block_size=1);w.send(None)
for i in range(3,301,3):
    frame=Image.new('RGB',(1038,1296),(23,26,32))
    draw=ImageDraw.Draw(frame)
    for j,name in enumerate(groups):
        y=j*324
        z=a[(a['group']==name)&(a['frame']==i)][0]
        draw.text((12,y+6),labels[j],fill='#f6dbac',font_size=17)
        draw.text((530,y+6),f'EVIS    {z["count"]:,} events     |     100 ms     |     {i/30:.1f} s',fill='#a1ddf7',font_size=17)
        with Image.open(d/(name+'rgb')/f'{i:03d}.png') as im:
            frame.paste(im.resize((1038,291),Image.Resampling.NEAREST),(0,y+33))
    w.send(np.asarray(frame).tobytes())
w.close()
reader=ff.read_frames(str(d/'rgb-events.mp4'))
print(next(reader)['size'],sum(1 for _ in reader))
