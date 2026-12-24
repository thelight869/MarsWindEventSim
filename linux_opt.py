import sys,subprocess,struct
from pathlib import Path
import numpy as np
from src.events import EVENT_DTYPE,event_image
if sys.argv[1]=='worker':
    sys.path.insert(0,'third_party/EVIS-isaac')
    from src.evis import EvisSensor
    sensor=EvisSensor(.24)
    for i in range(301):
        buf=sys.stdin.buffer.read(360*640*12)
        img=np.frombuffer(buf,'f').reshape(360,640,3).copy()
        e=sensor.sample(img,round(i*1e6/30))
        sys.stdout.buffer.write(struct.pack('<I',len(e))+e.tobytes())
        sys.stdout.buffer.flush()
    sys.exit()
import render97 as r
from PIL import Image
class Bridge:
    def __init__(self,threshold):
        assert threshold==.24
        self.p=subprocess.Popen([str(Path.home()/'miniconda3/envs/mamba_ldcrf_env/bin/python'),'-B',__file__,'worker'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        self.i=0
    def sample(self,img,ts):
        assert img.dtype==np.float32 and img.shape==(360,640,3) and ts==round(self.i*1e6/30)
        self.p.stdin.write(img.tobytes());self.p.stdin.flush()
        n=struct.unpack('<I',self.p.stdout.read(4))[0]
        e=np.frombuffer(self.p.stdout.read(n*EVENT_DTYPE.itemsize),EVENT_DTYPE)
        self.i+=1
        if self.i==301:assert self.p.wait()==0
        return e
tag=sys.argv[1]
dest=r.folder('L'+tag)
dest.mkdir(parents=True)
if tag=='97ref':
    folder=r.folder
    r.folder=lambda k:dest if k=='97ref' else folder(k)
    r.EvisSensor=Bridge
    r.render('ref')
else:
    assert tag=='92r'
    (dest/'preview_frames').mkdir()
    (dest/'optical_depth').symlink_to((r.folder('92r')/'optical_depth').resolve())
    s=Bridge(.24);raw=[];rows=[]
    for i in range(301):
        tau=np.load(dest/'optical_depth'/f'{i:06d}.npy').astype('f')
        r.op.opacity=lambda *args:-np.expm1(-tau)
        pic,linear=r.op.composite(r.rgb,r.hdr.copy(),r.depth,[1],None)
        e=s.sample(linear,round(i*1e6/30))
        raw.append(e);rows.append([i,np.mean(-np.expm1(-tau[r.op.sky_mask])),len(e)])
        canvas=Image.new('RGB',(1280,391));canvas.paste(Image.fromarray(pic),(0,31))
        canvas.paste(Image.fromarray(event_image(e,(360,640))),(640,31))
        canvas.save(dest/'preview_frames'/f'{i:06d}.png',compress_level=1)
        if i%60==0:print(i,len(e),flush=True)
    e=np.concatenate(raw)
    np.savez_compressed(dest/'events.npz',**{k:e[k] for k in 'xytp'})
    np.savetxt(dest/'replay.csv',rows,delimiter=',',header='frame,sky_mean_opacity,events',comments='')
