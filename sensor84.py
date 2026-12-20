from compare84 import *
from density9 import AerosolOptics,json
sys.path.insert(0,'third_party/EVIS-isaac')
from src.evis import EvisSensor
d=root/'gust_front'
bg=np.load(d/'background.npz')
cam=json.load(open(d/'camera_config.json',encoding='utf-8-sig'))
op=AerosolOptics(cam,cam['aerosol'])
op.set_view(bg['eye'],bg['basis'])
rgb,hdr,depth=[bg[k] for k in ['rgb','hdr','depth']]
sensors=[EvisSensor(.24),EvisSensor(.24)]
z=np.random.default_rng(42).normal(size=(360,640)).clip(-2.5,2.5)
sensors[1].processor.threshold=sensors[1].torch.tensor((.24*(1+.12*(z-z.mean()))).astype('f'))
writer=ff.write_frames(str(root/'sensor.mp4'),(1280,752),fps=30,codec='libx264',quality=8,macro_block_size=1)
writer.send(None)
rows=[];raw=[]
for i in range(211):
    tau=np.load(d/'optical_depth'/f'{i:06d}.npy').astype('f')
    op.opacity=lambda *args:-np.expm1(-tau)
    frame,linear=op.composite(rgb,hdr.copy(),depth,[1],None)
    canvas=Image.new('RGB',(1280,752),'#141518')
    ImageDraw.Draw(canvas).text((10,8),f'V8.4   {i/30:.2f}s     TOP: uniform C=0.24       BOTTOM: fixed pixel variation, mean C=0.24',fill='white')
    row=[i]
    for j,s in enumerate(sensors):
        e=s.sample(linear,round(i*1e6/30))
        if j:raw.append(e)
        view=np.zeros_like(frame)
        view[e['y'],e['x']]=np.where((e['p']>0)[:,None],[255,50,40],[0,200,255])
        mask=np.zeros((194,346),bool)
        mask[(e['y']*194./360).astype(int),(e['x']*346./640).astype(int)]=True
        row.extend([len(e),*stats(mask)])
        canvas.paste(Image.fromarray(frame),(0,32+360*j))
        canvas.paste(Image.fromarray(view),(640,32+360*j))
    writer.send(canvas.tobytes());rows.append(row)
    if i==155:canvas.resize((800,470)).save(root/'sensor.jpg')
writer.close()
reader=ff.read_frames(str(root/'sensor.mp4'));next(reader);assert sum(1 for _ in reader)==211
np.savez_compressed(root/'variant.npz',events=np.concatenate(raw))
a=np.array(rows)
np.savetxt(root/'sensor.csv',a,delimiter=',',header='frame,n0,active0,right0,isolated0,largest0,n1,active1,right1,isolated1,largest1',comments='')
print(np.nanmedian(a[140:189],axis=0),a[:,[1,6]].sum(0),np.genfromtxt(d/'wind_labels.csv',delimiter=',',names=True)['events'].sum())
