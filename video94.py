from export8 import *
import csv
root=Path('outputs/event94')
rows=list(csv.DictReader(open(root/'frames.csv')))
assert len(rows)==2401
rates=(30,120,240)
data=[]
for h in rates:
    step=240//h
    ids=np.array([int(r['frame']) for r in rows if r['n'+str(h)]!=''])
    assert np.array_equal(ids,np.arange(0,2401,step))
    e=np.load(root/f'sim{h}.npz')
    t=e['t']
    a=np.rint(ids*1e6/240).astype(int)
    assert np.all(np.isin(t,a))
    count=np.array([int(rows[i]['n'+str(h)]) for i in ids])
    assert np.array_equal(t,np.repeat(a,count))
    print(h,len(ids),len(set(rows[i]['rgb_hash'] for i in ids)),len(t),sum(t<=500000),flush=True)
    data.append((tuple(e[k] for k in 'xyp'),t.searchsorted(np.rint(np.arange(2401)*1e6/240).astype(int),side='right')))
def render(slow):
    name='slow8' if slow else 'normal'
    # highest activity two seconds, start on a 30 Hz boundary
    start=int(np.argmax(np.convolve(np.diff(data[2][1]),np.ones(480),mode='valid')[::8]))*8
    print(name,start,flush=True)
    frames=range(start+1,start+481) if slow else range(8,2401,8)
    path=root/(name+'.mp4')
    w=ff.write_frames(str(path),(1280,1188),fps=30,codec='libx264',quality=9,macro_block_size=1)
    w.send(None)
    for i in frames:
        frame=Image.new('RGB',(1280,1188),(22,25,30))
        draw=ImageDraw.Draw(frame)
        for row,(h,((x,y,p),idx)) in enumerate(zip(rates,data)):
            step=240//h
            k=i-i%step
            z=row*396
            with Image.open(root/'rgb'/f'{k:05d}.png') as rgb:frame.paste(rgb,(0,z+36))
            window=step if slow else 8
            l,r=idx[max(0,k-window)],idx[k]
            img=np.full((360,640,3),16,'uint8')
            np.maximum.at(img,(y[l:r],x[l:r]),np.where((p[l:r]>0)[:,None],[255,16,16],[16,180,255]).astype('uint8'))
            frame.paste(Image.fromarray(img),(640,z+36))
            color=['#fde2ac','#99e5f8','#a2edd1'][row]
            draw.text((12,z+8),f'{h} FPS   RGB    #{k//step:04d}     {k/240:.4f} s      '+('1/8 speed' if slow else '1x'),fill=color,font_size=18)
            draw.text((650,z+8),f'EVIS     {window*1000/240:.2f} ms     |     {r-l:,} events',fill=color,font_size=18)
        w.send(np.asarray(frame).tobytes())
    w.close()
    reader=ff.read_frames(str(path))
    assert next(reader)['size']==(1280,1188)
    assert sum(1 for _ in reader)==len(frames)
    print('decoded',name,len(frames),flush=True)
render(True)
render(False)
