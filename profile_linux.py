import sys,time,json,numpy as np,collections,tempfile,imageio_ffmpeg as ff
from src.volume import DustVolume
from src.dynamics import ParticleDynamics
from src.aerosol import AerosolOptics
from scipy.sparse import csr_matrix
c=json.load(open('configs/volume92.json'))
p=ParticleDynamics(c['dust'],c['dynamics'],42)
v=DustVolume(p,c['volume'])
v.step(0,6.8,180,1)
clock=time.perf_counter
times=collections.Counter()
def trace(f,e,a):
    if f.f_code.co_name not in ('step','_advance','refresh') or not f.f_code.co_filename.endswith('/volume.py'):return
    if e=='call':return trace
    now=clock()
    if id(f) in state:
        line,t=state[id(f)]
        times[line]+=now-t
    if e=='return':state.pop(id(f),None)
    else:state[id(f)]=f.f_lineno,now
    return trace
state={}
start=clock()
sys.settrace(trace)
for i in range(9):v.step(1/30,6.8,180,1)
sys.settrace(None)
print('9 steps ms',1000*(clock()-start),'shape',v.c.shape,'added',v.added,'min',v.c.min())
for k,r in dict(wind=[92],project=[105],lift=range(239,247),transport=range(267,274),diff=[274],deposition=range(280,283),flux=[275,276],advance=[250,253]).items():print(k,sum(times[i] for i in r)*1000)
print(times)
op=AerosolOptics(c['camera'],next(z['aerosol'] for z in c.values() if isinstance(z,dict) and 'aerosol' in z))
depth=np.full((360,640),25,'f')
lo=v.lo
s=open('render97.py').read()
exec(s[s.index('y,x='):s.index('def grid')])
start=clock()
mat=projection(.5)
print('CSR build ms',1000*(clock()-start))
def test(label,fn):
    fn()
    data=[]
    for _ in range(5):
        t=clock();fn();data.append(1000*(clock()-t))
    print(label,np.median(data))
test('CSR ms',lambda:mat@v.c.ravel())
rgb=np.full((360,640,3),128,'uint8')
hdr=rgb.astype('f')/255
test('background composite ms',lambda:op.composite(rgb,hdr,depth,[],[]))
with tempfile.TemporaryDirectory(dir='logs') as d:
    test('save ms',lambda:np.save(d+'/a.npy',v.c))
    writer=ff.write_frames(d+'/test.mp4',(640,360),fps=30,macro_block_size=1)
    start=clock();next(writer)
    for _ in range(30):writer.send(rgb)
    writer.close();print('encode ms/frame',1000*(clock()-start)/30)
