from mstorm_view import *
def cache():
 d=base/'slows';d.mkdir(exist_ok=True)
 for k in range(100):
    if (d/f'{k}.npy').exists():continue
    stack=np.stack([photo(240,round(j*1920/500)) for j in range(k*50+1,k*50+51)])
    np.save(d/'tmp.npy',stack);(d/'tmp.npy').replace(d/f'{k}.npy')
    if k%10==9:print(k,flush=True)
def slow():
 e,t=stream(240)
 tpl=canvas(2,1,[('MVP 01    /    RGB    ·    240 Hz 风场','white'),('IEBCS    /    2 ms 连续窗口','#ffcb89')],'120 FPS    ·    0.24× 慢放    ·    输运与光学 1920 Hz    ·    RGB 最近采样，无插帧    ·    阈值 ±0.24    ·    ON 红    OFF 青')
 p=encoder('2ms',1280,440);lo=0
 for k in range(100):
    path=base/'slows'/f'{k}.npy';waitfile(path)
    for j,rgb in enumerate(np.load(path),1):
        ts=(k*50+j)*2000;h=t.searchsorted(ts,'right')
        im=tpl.copy();insert(im,0,rgb);text(im,449,27,f'{ts/1e6:8.5f} s')
        insert(im,1,event_image(e[lo:h],(360,640)),h-lo)
        p.stdin.write(im.tobytes());lo=h
    if k%10==9:print(k,flush=True)
 close(p);assert lo==len(e)
def compare():
 import v10common as old
 a=[old.stream(240),stream(240)]
 tpl=canvas(2,2,[('V10.0    /    原场景    ·    RGB','#dec6a8'),('IEBCS    /    原场景','#dec6a8'),('MVP 01    /    新场景    ·    RGB','#89ddff'),('IEBCS    /    新场景','#89ddff')],'120 FPS   ·   原速 8.33 ms 全事件   ·   风场 240 Hz   ·   输运与光学 1920 Hz   ·   无插帧   ·   阈值 ±0.24   ·   ON 红   OFF 青')
 p=encoder('compare',1280,840);prev=0
 for i,ts in enumerate(frames,1):
    im=tpl.copy()
    for row,(e,t) in enumerate(a):
        src=[old.folder(240),folder(240)][row]/'rgb120'/f'{i}.png';waitfile(src)
        l,h=t.searchsorted([prev,ts],side='right')
        insert(im,row*2,cv.imread(str(src))[:,:,::-1]);text(im,449,row*400+27,f'{ts/1e6:8.5f} s')
        insert(im,row*2+1,event_image(e[l:h],(360,640)),h-l)
    if i in [360,600,840]:Image.fromarray(im).save(base/f'compare-{i}.png')
    prev=ts;p.stdin.write(im.tobytes())
 close(p)
if __name__=='__main__':dict(cache=cache,slow=slow,compare=compare)[sys.argv[1]]()
