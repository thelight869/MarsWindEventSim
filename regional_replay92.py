"""Regional suspended dust, advected by recorded longitudinal shear.
One frozen random 3D upstream concentration, independent of image coordinates.
Replays the fixed-view depth/HDR capture and recalculates EVIS."""
from report87 import *
from scipy.ndimage import gaussian_filter,map_coordinates
from src.aerosol import AerosolOptics
from src.events import event_image
from src.evis import EvisSensor
import json
sys.path.insert(0,'third_party/EVIS-isaac')
class Regional:
    def __init__(self,op,depth):
        rng=np.random.default_rng(42)
        # 0.25m x, 0.25m y, 0.125m z, independent continuous material coordinates
        shape=(640,165,97)
        self.cloud=np.zeros(shape,'f')
        for scale,w in [((7.,3.,3.),.56),((3.,1.2,1.0),.76)]:
            q=gaussian_filter(rng.standard_normal(shape,dtype='f'),scale)
            self.cloud+=q*(w/q.std())
        self.cloud=np.exp(np.clip(self.cloud-.44,-2.7,1.8)).astype('f')
        x=np.arange(640)*.25
        y=np.arange(165)*.25-10
        # Tilted initial front in world space. Inlet continues beyond x=40.
        phase=np.clip((x[:,None]-27-.60*(y[None,:]-8))/14,0,1)
        self.cloud*=(phase*phase*(3-2*phase))[:,:,None]
        self.cloud*=.070
        rays=op.sky_rays[1::2,1::2]
        rays=(rays/rays[:,:,2:])@op.basis.T
        self.layers=[]
        for z in np.arange(.4,35.3,.5):
            xyz=op.eye+rays*z
            ok=(xyz[...,2]<9.9)&(xyz[...,2]>-1.9)&(xyz[...,1]<30)
            if not ok.any():continue
            x,y,h=xyz[ok].T
            self.layers.append((np.where(ok.ravel())[0],np.array([x*4,(y+10)*4,(h+2)*8],'f'),
              np.array([(y+10)*2-.5,(h+2)*2-.5],'f'),np.linalg.norm(rays[ok],axis=1).astype('f')*.5))
        self.depth=np.where((depth>0)&np.isfinite(depth),depth,100)
        self.travel=np.zeros((80,24),'f')
    def integrate(self,vel):
        self.travel+=vel
        a=np.zeros((len(self.layers)+1,180*320),'f')
        for i,(ids,q,lookup,dist) in enumerate(self.layers):
            loc=q.copy()
            loc[0]+=4*map_coordinates(self.travel,lookup,order=1,mode='nearest')
            a[i+1,ids]=map_coordinates(self.cloud,loc,order=1,mode='constant')*dist
        np.cumsum(a,axis=0,out=a)
        t=np.clip((self.depth-.15)*2,0,len(self.layers)-.001)
        k=t.astype(int)
        yy,xx=np.indices(t.shape)
        grid=[t.astype('f'),np.clip((yy-.5)/2,0,179).astype('f'),np.clip((xx-.5)/2,0,319).astype('f')]
        return map_coordinates(a.reshape(len(a),180,320),grid,order=1,mode='nearest')
def replay():
    d=folder('92')
    target=folder('92r')
    for f in ['optical_depth','preview_frames']:(target/f).mkdir(exist_ok=True,parents=True)
    bg=np.load(d/'background.npz')
    cam=json.load(open(d/'camera_config.json',encoding='utf-8-sig'))
    op=AerosolOptics(cam,cam['aerosol'])
    op.set_view(bg['eye'],bg['basis'])
    rgb,hdr,depth=bg['rgb'],bg['hdr'],bg['depth']
    s=EvisSensor(.24);layer=Regional(op,depth)
    raw=[];diag=[]
    def wind(i):
        v=volume('92',i)[1][...,0]
        n=(v!=0).sum(0)
        return gaussian_filter(-v.sum(0)/np.maximum(n,1),(.7,.65)).astype('f')
    u=wind(0)
    for i in range(301):
        if i%3==0:
            import time
            for _ in range(120):
                if (d/'volume'/f'{i:06d}.npz').is_file():break
                time.sleep(2)
            u=wind(i)
        tau=np.load(d/'optical_depth'/f'{i:06d}.npy').astype('f')
        regional=layer.integrate(u/30 if i else 0)
        # Optical mixture, no pixel masks or temporal blending.
        tau=.65*tau+regional
        op.opacity=lambda *args:-np.expm1(-tau)
        pic,linear=op.composite(rgb,hdr.copy(),depth,[1],None)
        e=s.sample(linear,round(i*1e6/30));raw.append(e)
        diag.append([i,np.mean(-np.expm1(-tau[op.sky_mask])),regional.mean(),len(e)])
        np.save(target/'optical_depth'/f'{i:06d}.npy',tau.astype('f2'))
        canvas=Image.new('RGB',(1280,391));canvas.paste(Image.fromarray(pic),(0,31))
        canvas.paste(Image.fromarray(event_image(e,(360,640))),(640,31))
        canvas.save(target/'preview_frames'/f'{i:06d}.png',compress_level=1)
        if i%60==0:print(diag[-1],flush=True)
    events=np.concatenate(raw)
    np.savez_compressed(target/'events.npz',**{k:events[k] for k in 'xytp'})
    np.savetxt(target/'replay.csv',diag,delimiter=',',header='frame,sky_mean_opacity,regional_mean_tau,events',comments='')
if __name__=='__main__':replay()
