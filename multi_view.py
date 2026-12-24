import th01common as common
from th01common import *
from iebcs_daily import CODE,THRESHOLD
assert THRESHOLD==.10
slow=sys.argv[1]=='slow'
mode='2ms' if slow else 'full'
start,ends,ids=clock(slow)
rows=[]
for path in (Path("outputs/light01"),Path("outputs/light02")):
 common.root=path
 e,t=get(CODE)
 idx=np.r_[0,t.searchsorted(ends,'right')]
 assert idx[-1]==len(e) and np.array_equal(np.diff(idx),np.load(path/'10'/(mode+'.npz'))['events'])
 rows.append((path,e,idx))
tpl=canvas(2,2,[(v+'    /    '+label,col) for v,col in [('Light01   单次散射','#e0e7ef'),('Light02   多次散射','#82e8d4')] for label in ('RGB','IEBCS    ±0.10')],'120 FPS    ·    '+('2 ms 连续窗口    ·    0.24× 慢放' if slow else '8.33 ms 全事件    ·    原速')+'    ·    风场 240 Hz    ·    RGB 窗口中心最近 1920 Hz 样本    ·    ON 红    OFF 青')
p=encoder('Light02-'+mode,1280,840)
N=50 if slow else 12
blocks=[None,None]
for i,j in enumerate(ids):
 im=tpl.copy()
 for row,(path,e,idx) in enumerate(rows):
    if i%N==0:blocks[row]=np.load(path/'rgb'/f'{i//N}.npy',mmap_mode='r')
    insert(im,row*2,blocks[row][(12 if slow else 0)+i%N])
    text(im,440,row*400+27,f'{j/1920:9.6f} s')
    l,h=idx[i:i+2]
    insert(im,row*2+1,event_image(e[l:h],(360,640)),h-l)
 if i==7*(500 if slow else 120)-1:Image.fromarray(im).save(out/f'Light02-{mode}.png')
 p.stdin.write(im.tobytes())
close(p)
print(mode,len(ids))
