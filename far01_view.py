from grain_common import *
from iebcs_daily import CODE,THRESHOLD
assert THRESHOLD==.10
slow=sys.argv[1]=='slow'
mode='2ms' if slow else 'full'
start,ends,ids=clock(slow)
rows=[]
for name in ['retreat01','far01']:
 path=Path('outputs')/name
 sys.argv[1]='../'+name
 e,t=get(CODE)
 idx=np.r_[0,t.searchsorted(ends,'right')]
 assert idx[-1]==len(e) and np.array_equal(np.diff(idx),np.load(path/'10'/(mode+'.npz'))['events'])
 rows.append((path,e,idx))
wind=np.loadtxt(out/'Wind01.csv',delimiter=',',skiprows=1)[:,-1]
assert len(wind)==4800
tpl=canvas(2,2,[(v+'    /    '+label,col) for v,col in [('Retreat01    原起沙区','#e0e7ef'),('Far01    前方 20 m 外起沙','#82e8d4')] for label in ('RGB','IEBCS    ±0.10')],'120 FPS   ·   '+('连续 2 ms    0.24×' if slow else '全事件 8.33 ms    1×')+'   ·   RGB 窗口中心    ·    ON 红    OFF 青')
foot=Image.fromarray(tpl)
g=ImageDraw.Draw(foot)
draw(g,(668,820),'W01   镜头前方 0.3 m 处的局地风速',16,'#91decf')
tpl=np.array(foot)
p=encoder('Far01-'+mode,1280,840)
N=50 if slow else 12
blocks=[None,None]
for i,j in enumerate(ids):
 im=tpl.copy()
 for row,(path,e,idx) in enumerate(rows):
    if i%N==0:
        folder=root/'grain' if not row and i//N<100 else path
        blocks[row]=np.load(folder/'rgb'/f'{i//N}.npy',mmap_mode='r')
    insert(im,row*2,blocks[row][(12 if slow else 0)+i%N])
    text(im,440,row*400+27,f'{j/1920:9.6f} s')
    l,h=idx[i:i+2]
    insert(im,row*2+1,event_image(e[l:h],(360,640)),h-l)
 text(im,1020,827,f'{wind[min(4799,int(np.rint(j/8)))]:5.2f} m/s')
 if not slow and i+1 in [360,480,840,960,1440,1920,2400]:Image.fromarray(im).save(Path('outputs/far01')/f'{mode}-{i+1}.png')
 p.stdin.write(im.tobytes())
close(p)
print(mode,len(ids))
