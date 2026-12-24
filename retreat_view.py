from grain_common import *
from iebcs_daily import CODE,THRESHOLD
assert THRESHOLD==.10
slow=sys.argv[1]=='slow'
mode='2ms' if slow else 'full'
start,ends,ids=clock(slow)
rows=[]
for name in ['grain','../retreat01']:
 path=root/name
 sys.argv[1]=name
 e,t=get(CODE)
 idx=np.r_[0,t.searchsorted(ends,'right')]
 assert idx[-1]==len(e) and np.array_equal(np.diff(idx),np.load(path/'10'/(mode+'.npz'))['events'])
 rows.append((path,e,idx))
def table(p):return np.genfromtxt(p,delimiter=',',names=True)
w0=table('outputs/sgs02/project240-0.csv');w1=table(root/'control/project240-286.csv')
wind=np.r_[w0['velocityRMS'],w1['velocityRMS'][w1['tick']>=19200]]
assert len(wind)==4800
samples=table(Path('outputs/retreat01/counts.csv'))
trans=samples['transmission']
assert len(trans)==601
tpl=canvas(2,2,[(v+'    /    '+label,col) for v,col in [('Grain01    整体减淡','#e0e7ef'),('Retreat01    定向退沙','#82e8d4')] for label in ('RGB','IEBCS    ±0.10')],'120 FPS   ·   '+('连续 2 ms    0.24×' if slow else '全事件 8.33 ms    1×')+'   ·   RGB 窗口中心    ·    ON 红    OFF 青')
foot=Image.fromarray(tpl)
g=ImageDraw.Draw(foot)
draw(g,(620,820),'场速 RMS',16,'#91decf')
draw(g,(915,820),'新版平均透射率',16,'#91decf')
tpl=np.array(foot)
p=encoder('Retreat01-'+mode,1280,840)
N=50 if slow else 12
blocks=[None,None]
for i,j in enumerate(ids):
 im=tpl.copy()
 for row,(path,e,idx) in enumerate(rows):
    if i%N==0:
        folder=root/'grain' if i//N<100 else path
        blocks[row]=np.load(folder/'rgb'/f'{i//N}.npy',mmap_mode='r')
    insert(im,row*2,blocks[row][(12 if slow else 0)+i%N])
    text(im,440,row*400+27,f'{j/1920:9.6f} s')
    l,h=idx[i:i+2]
    insert(im,row*2+1,event_image(e[l:h],(360,640)),h-l)
 text(im,718,827,f'{wind[min(j//8,4799)]:5.2f} m/s')
 text(im,1065,827,f'{100*np.interp(j,samples["tick"],trans):5.2f} %')
 if i+1 in [s*(500 if slow else 120) for s in (3,7,12,13,14,15,16,17,18,20)]:Image.fromarray(im).save(Path('outputs/retreat01')/f'{mode}-{i+1}.png')
 p.stdin.write(im.tobytes())
close(p)
print(mode,len(ids))
