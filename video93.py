from export8 import *
root=Path('outputs/event93')
streams=[np.load(root/f'sim{h}.npz') for h in (30,120,240)]
assert all(np.array_equal(streams[0][k],np.load('outputs/volume92r/gust_front/events.npz')[k]) for k in 'xytp')
edges=np.rint(np.arange(301)*1e6/30).astype('int64')
ranges=[s['t'].searchsorted(edges,side='right') for s in streams]
data=[tuple(s[k] for k in 'xyp') for s in streams]
w=ff.write_frames(str(root/'rgb-events.mp4'),(1280,1188),fps=30,codec='libx264',quality=9,macro_block_size=1)
w.send(None)
for i in range(1,301):
    rgb=Image.open(f'outputs/volume92r/gust_front/preview_frames/{i:06d}.png').crop((0,31,640,391))
    frame=Image.new('RGB',(1280,1188),(24,25,28))
    draw=ImageDraw.Draw(frame)
    for row,((x,y,p),ids,hz) in enumerate(zip(data,ranges,(30,120,240))):
        z=row*396
        frame.paste(rgb,(0,z+36))
        l,r=ids[i-1:i+1]
        img=np.full((360,640,3),16,'uint8')
        a=(y[l:r],x[l:r])
        np.maximum.at(img,a,np.where((p[l:r]>0)[:,None],[255,16,16],[16,180,255]).astype('uint8'))
        frame.paste(Image.fromarray(img),(640,z+36))
        draw.text((14,z+9),f'V9.2r   RGB     {i/30:05.2f} s',fill='white',font_size=17)
        draw.text((650,z+9),f'EVIS   {hz} Hz     |     33.33 ms     |     {r-l:,} events',fill='white',font_size=17)
    w.send(np.asarray(frame).tobytes())
w.close()
reader=ff.read_frames(str(root/'rgb-events.mp4'))
print(next(reader)['size'],sum(1 for _ in reader))
