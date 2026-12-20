from regional_replay92 import *
from src.events import srgb_to_linear
import time
out=Path('outputs/event96')
d=folder('92');bg=np.load(d/'background.npz')
cam=json.load(open(d/'camera_config.json',encoding='utf-8-sig'))
op=AerosolOptics(cam,cam['aerosol']);op.set_view(bg['eye'],bg['basis'])
rgb,hdr,depth=bg['rgb'],bg['hdr'],bg['depth']
def rho(a,axis):
    x=np.take(a,range(1,a.shape[axis]),axis=axis).ravel()
    y=np.take(a,range(a.shape[axis]-1),axis=axis).ravel()
    return (x@y)/(np.linalg.norm(x)*np.linalg.norm(y)+1e-20)
def stats(a):
    z=a-a.mean()
    pow=np.abs(np.fft.fftn(z))**2
    freq=sum(np.fft.fftfreq(n).reshape([n if j==k else 1 for j in range(z.ndim)])**2 for k,n in enumerate(z.shape))
    return [np.mean([rho(z,j) for j in range(z.ndim)]),pow[freq>.25**2].sum()/max(pow.sum(),1e-20),z.std()]
def mask(m):
    b=cv.connectedComponentsWithStats(m.astype('uint8'),connectivity=8)[2][1:,4]
    return [m.sum(),(b==1).sum()/b.sum(),b.max()/b.sum()] if len(b) else [0,np.nan,np.nan]
def rank(a):
    x=np.abs(a)
    return mask((x>=np.partition(x.ravel(),-800)[-800])&(x>0))
def save(name,header,rows):
    with open(out/(name+'.csv'),'w',newline='') as f:
        w=csv.writer(f);w.writerow(header.split());w.writerows(rows)
def pic(tau):
    op.opacity=lambda *args:-np.expm1(-tau)
    return op.composite(rgb,hdr.copy(),depth,[1],None)[0]
if __name__=='__main__':
    s=[];rows=[];prev=None
    for i in range(0,301,3):
        c=volume('92',i)[0]
        if i:
            s.append([i,*stats(c-prev),*stats(c),*rank((c-prev).sum(axis=2))])
        prev=c
    save('volume','frame delta_rho delta_hf delta_std rho hf std column_n column_iso column_largest',s)
    for name in ['base','fineZ','fineXY','fineBoth']:
        sensor=EvisSensor(.24)
        frames=out/(name+'rgb');frames.mkdir(exist_ok=True)
        for i in range(0,301,3):
            path=out/name/f'{i:03d}.npy'
            for _ in range(1200):
                if path.exists() and path.stat().st_size==921728:break
                time.sleep(1)
            local=np.load(path)
            baseline=np.load(out/'base'/path.name)
            full=np.load(folder('92r')/'optical_depth'/f'{i:06d}.npy').astype('f')
            tau=np.maximum(0,full+.65*.68*(local-baseline))
            image=pic(tau)
            im=cv.resize(image,(346,194),interpolation=cv.INTER_AREA)
            linear=srgb_to_linear(im)
            light=np.log(linear@np.array([.2126,.7152,.0722],'f')+1e-5)
            e=sensor.sample(linear,round(i/30*1e6))
            m=np.zeros((194,346),'uint8')
            m[e['y'],e['x']]=1
            if i:
                rows.append([name,i,*stats(local-old),*stats(light-last),*rank(light-last),*mask(m),len(e),abs(local-baseline).mean(),np.mean(1-np.exp(-tau))])
            canvas=np.full((194,692,3),16,'uint8');canvas[:,:346]=im
            np.maximum.at(canvas,(e['y'],e['x'].astype(int)+346),np.where((e['p']>0)[:,None],[255,16,16],[16,180,255]).astype('uint8'))
            Image.fromarray(canvas).save(frames/f'{i:03d}.png',compress_level=1)
            old=local;last=light
        save('optics','group frame local_rho local_hf local_std rgb_rho rgb_hf rgb_std rank_n rank_iso rank_largest active isolated largest count tau_mae opacity',rows)
        print(name,'done',flush=True)
