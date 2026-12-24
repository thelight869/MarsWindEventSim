from mstorm_view import *
slow=sys.argv[1]=='slow'
tag='center-2ms' if slow else 'center'
e,t=stream(240)
ends=np.arange(2000,10000001,2000) if slow else frames
start=np.r_[0,ends[:-1]]
mid=(start+ends)/2
old=np.rint(ends*1920/1e6).astype(int)
new=np.rint(mid*1920/1e6).astype(int)
idx=t.searchsorted(ends,'left')
indices=t.searchsorted(ends,'right')
assert indices[-1]==len(t) and t[0]>0
for name,q in [('old',old),('center',new)]:
 err=np.repeat(q*1e6/1920,np.diff(np.r_[0,indices]))-t
 print(name,len(t),'signed mean,median,abs mean, abs p95 ms',np.array([err.mean(),np.median(err),abs(err).mean(),np.percentile(abs(err),95)])/1000,flush=True)
tpl=canvas(2,1,[('MVP 01    /    RGB    ·    窗口中心','white'),('IEBCS    /    '+('2 ms 连续窗口' if slow else '8.33 ms 全事件'),'#8be3f0')],'120 FPS    ·    '+('0.24× 慢放' if slow else '原速')+'    ·    240 Hz 风场    ·    RGB 取最近 1920 Hz 样本，无插帧    ·    阈值 ±0.24    ·    ON 红    OFF 青')
p=encoder(tag,1280,440)
lo=0
with open(base/(tag+'.csv'),'w') as f:
 w=csv.writer(f);w.writerow('frame,start_exclusive_us,end_inclusive_us,old_optical_index,new_optical_index,rgb_time_us,n'.split(','))
 for i,(j,h) in enumerate(zip(new,indices)):
    rgb=photo(240,j)
    im=tpl.copy();insert(im,0,rgb);text(im,438,27,f'{j/1920:9.6f} s')
    insert(im,1,event_image(e[lo:h],(360,640)),h-lo)
    w.writerow([i+1,start[i],ends[i],old[i],j,j*1e6/1920,h-lo])
    p.stdin.write(im.tobytes());lo=h
    if (i+1)%500==0:print(i+1,flush=True)
close(p);assert lo==len(t)
