from th01common import *
from iebcs_daily import CODE,THRESHOLD
slow=sys.argv[1]=='slow'
tag=f'Daily-{CODE:03d}-'+('2ms' if slow else 'full')
e,t=get(CODE)
start,ends,new=clock(slow)
indices=t.searchsorted(ends,'right')
assert indices[-1]==len(t)
assert np.array_equal(np.diff(np.r_[0,indices]),np.load(root/str(CODE)/('2ms.npz' if slow else 'full.npz'))['events'])
tpl=canvas(2,1,[('MVP 01    /    RGB    ·    窗口中心','white'),('IEBCS    /    '+('2 ms 连续窗口' if slow else '8.33 ms 全事件'),'#8be3f0')],'120 FPS    ·    '+('0.24× 慢放' if slow else '原速')+'    ·    240 Hz 风场    ·    RGB 取最近 1920 Hz 样本，无插帧    ·    阈值 ±'+format(THRESHOLD,'.2f')+'    ·    ON 红    OFF 青')
p=encoder(tag,1280,440)
N=50 if slow else 12
lo=0
for i,(j,h) in enumerate(zip(new,indices)):
    if not i%N:block=np.load(root/'rgb'/f'{i//N}.npy',mmap_mode='r')
    rgb=block[(12 if slow else 0)+i%N]
    im=tpl.copy();insert(im,0,rgb);text(im,438,27,f'{j/1920:9.6f} s')
    insert(im,1,event_image(e[lo:h],(360,640)),h-lo)
    p.stdin.write(im.tobytes());lo=h
close(p)
print(tag,len(indices),lo)
