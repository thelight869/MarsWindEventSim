from th01common import *
def movie(slow):
 mode='2ms' if slow else 'full'
 desc='连续 2 ms   /   0.24 倍速' if slow else '全事件 8.33 ms   /   原速'
 labels=[('MVP 01    /    RGB    ·    窗口中心','white')]+[(f'IEBCS    /    ±{c/100:.2f}',color) for c,color in zip(codes,['#b3c9dc','#92deed','#87efc0','#ffce86','#ff9580'])]
 template=canvas(3,2,labels,desc+'      ·      120 FPS      ·      风场 240 Hz      ·      光学 1920 Hz      ·      正事件 红    /    负事件 青    /    双极性 浅粉      ·      每窗计数包含重复触发')
 starts,ends,j=clock(slow)
 streams=[]
 for c in codes:
    e,t=get(c);idx=np.r_[0,t.searchsorted(ends,'right')]
    assert idx[-1]==len(t)
    streams.append((e,idx))
    del t
 p=encoder('TH-'+mode,1920,840)
 N=50 if slow else 12
 for i,end in enumerate(ends):
    if i%N==0:
        block=np.load(root/'rgb'/f'{i//N}.npy',mmap_mode='r')
        if i%(10*N)==0:print(mode,i,flush=True)
    im=template.copy()
    insert(im,0,block[(12 if slow else 0)+i%N])
    text(im,446,27,f'{j[i]/1920:8.5f} s')
    for n,(e,idx) in enumerate(streams,1):
        l,h=idx[i:i+2]
        insert(im,n,event_image(e[l:h],(360,640)),h-l)
    text(im,1530,827,f'{starts[i]/1000:9.3f} - {end/1000:9.3f} ms')
    if end in [3000000,7000000]:Image.fromarray(im).save(root/f'{mode}-{end}.png')
    p.stdin.write(im.tobytes())
 close(p);print('finished',len(ends))
if __name__=='__main__':movie(sys.argv[1]=='2ms')
