"""Evaluate staged RGB contrast and export the actual Isaac capture."""
from pathlib import Path
import sys
import numpy as np
from PIL import Image,ImageDraw
import imageio_ffmpeg as ff

import cv2 as cv

def analyse(name,d=None):
    base=Path('outputs')/name
    if d is None: d=base/'gust_front'
    v=ff.write_frames(str(base/'rgb-events.mp4'),(1280,392),fps=30,codec='libx264',quality=8,macro_block_size=1)
    v.send(None)
    frames=[]
    for p in sorted((d/'preview_frames').glob('*.png')):
        with Image.open(p) as im:
            a=np.array(im.convert('RGB'))
        v.send(np.pad(a,((0,1),(0,0),(0,0))).tobytes())
        frames.append(a[31:,:640])
    v.close()
    reader=ff.read_frames(str(base/'rgb-events.mp4'));next(reader)
    assert len(frames)==sum(1 for _ in reader)==211
    y=np.array(frames,dtype='f')@np.array([.2126,.7152,.0722],'f')
    sky=y[:,32:117,60:570].mean((1,2))
    def span(l,r,t,b):
        q=np.percentile(y[:,t:b,l:r],[5,95],axis=(1,2))
        return q[1]-q[0]
    ridge=span(100,294,116,158)
    rock=span(320,420,174,245)
    plain=span(104,296,162,208)
    # Same 20x9 analysis cells, adjusted to the registered terrain region.
    a=np.array([cv.resize(z[150:330,20:620],(400,180),interpolation=cv.INTER_AREA) for z in y])
    detail=np.array([z-cv.GaussianBlur(z,(13,13),2) for z in a])
    detail=detail.reshape(-1,9,20,20,20).std((2,4))
    ref=np.median(detail[:20],0)
    ok=ref>=2
    def area(z):
        mask=(z<=.6*ref)&ok
        n,_,s,_=cv.connectedComponentsWithStats(mask.astype('uint8'),connectivity=4)
        if n<2:return [0,np.nan,0]
        r=s[1:][s[1:,4].argmax()]
        return [mask.sum()/ok.sum(),r[4]/mask.sum(),r[2]/20]
    g=np.array([area(z) for z in detail])
    ratios=np.stack([sky,ridge,plain,rock],1)
    ratios/=np.median(ratios[:20],0)
    dyn=np.genfromtxt(d/'dynamics_samples.csv',delimiter=',',names=True)
    err=abs(dyn['volume_in']-dyn['volume_out']-dyn['volume_mass'])/np.maximum(dyn['volume_in'],1e-8)
    print(name,'closure',err.max(),'usable',ok.sum())
    edges=np.rint(np.array([0,51,71,87,103,108,146,163])*211/163).astype(int)
    a=np.c_[np.arange(211)/30,ratios,g,dyn['sky_mean_opacity'],err]
    np.savetxt(base/'progress.csv',a,delimiter=',',header='seconds,sky,ridge,plain,rock,area,connected,width,sky_opacity,balance_error',comments='')
    sheet=Image.new('RGB',(960,4*300),'#17191c')
    draw=ImageDraw.Draw(sheet)
    for j,(l,h) in enumerate(zip(edges,edges[1:])):
        i=(l+h)//2
        print(j+1,l,h-1, np.round(a[[l,h-1],5],2), np.round(a[i,[2,4,6,7,8]],2))
    for j,i in enumerate([0,45,75,90,105,120,150,210]):
        x,y0=j%2*480,j//2*300
        sheet.paste(Image.fromarray(frames[i]).resize((480,270)),(x,y0+30))
        draw.text((x+12,y0+8),f'{i/30:.2f} s    |    Sky opacity {a[i,8]:.0%}    |    Rock contrast {a[i,4]:.0%}',fill='white')
    sheet.save(base/'stages.jpg',quality=94)
    if (d/'optical_depth').exists():
        heat=ff.write_frames(str(base/'optical-depth.mp4'),(640,360),fps=30,codec='libx264',quality=8,macro_block_size=1)
        heat.send(None)
        for i in range(211):
            tau=np.load(d/'optical_depth'/f'{i:06d}.npy').astype('f')
            assert np.isfinite(tau).all() and tau.min()>=0
            heat.send(cv.applyColorMap(np.clip(tau*51,0,255).astype('uint8'),cv.COLORMAP_INFERNO)[:,:,::-1].tobytes())
        heat.close()
        r=ff.read_frames(str(base/'optical-depth.mp4'));next(r);assert sum(1 for _ in r)==211
if __name__=='__main__':
    for k in sys.argv[1:]:analyse(k)
