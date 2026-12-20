from compare85 import *
def load(k,i):
    with np.load(Path('outputs')/('volume85'+k)/'gust_front/volume'/f'{i:06d}.npz') as f:
        return f['extinction'],f['velocity'].astype('f')
def evaluate(c,v,next_c,cell=.25):
    # Backtrace from interior cells by one snapshot interval; identical mask.
    shape=c.shape
    base=np.indices(shape,dtype='f').reshape(3,-1).T
    keep=((base>5)&(base<np.array(shape)-6)).all(1)&(next_c.ravel()>.025)
    # Gusts can carry material in from outside the sampled domain.
    # Require both reference and local departures to have a full interpolation stencil.
    for speed in (np.array([-6.8,0,0]),v.reshape(-1,3)):
        origin=base-speed*.1/cell
        keep &= ((origin>=0)&(origin<np.array(shape)-1)).all(1)
    base=base[keep]
    if not len(base):return [0,np.nan,np.nan]
    def error(speed):
        p=base-speed*.1/cell
        lo=np.floor(p).astype(int)
        w=p-lo
        pred=np.zeros(len(base))
        assert np.all(lo>=0) and np.all(lo+1<shape)
        for idx in np.ndindex(2,2,2):
            pred+=c[tuple((lo+idx).T)]*np.prod(np.where(idx,w,1-w),1)
        return abs(next_c.ravel()[keep]-pred).mean()
    return [len(base),error(np.array([-6.8,0,0])),error(v.reshape(-1,3)[keep])]
def panel(c,v,side):
    if side:
        grid=c[:,22,:].T[::-1]
        vel=v[:,22,:,:].transpose(1,0,2)[::-1]
        dy=2
    else:
        grid=c[:,:,9].T[::-1]
        vel=v[:,:,9,:].transpose(1,0,2)[::-1]
        dy=1
    img=cv.applyColorMap(np.clip(grid*255/.9,0,255).astype('uint8'),cv.COLORMAP_INFERNO)
    img=cv.resize(img,None,fx=8,fy=8,interpolation=cv.INTER_NEAREST)
    for y in range(3,len(grid),7):
        for x in range(4,80,8):
            u=vel[y,x]
            cv.arrowedLine(img,(x*8+4,y*8+4),(int(x*8+4+5*u[0]),int(y*8+4-5*u[dy])),(210,235,245),1,cv.LINE_AA,tipLength=.26)
    return Image.fromarray(img[:,:,::-1])
def main():
    writer=ff.write_frames(str(dest/'flow.mp4'),(1280,896),fps=10,codec='libx264',quality=8,macro_block_size=1)
    writer.send(None)
    rows=[]
    for i in range(0,211,3):
        canvas=Image.new('RGB',(1280,896),'#15191d')
        for j,k in enumerate('cd'):
            c,v=load(k,i)
            if i<210:rows.append([j,i,phases[i],*evaluate(c,v,load(k,i+3)[0])])
            x=j*640
            draw=ImageDraw.Draw(canvas)
            draw.text((x+12,8),f'{k.upper()}   {i/30:.1f} s    Top view   z = 1.375 m    |    extinction 0 to 0.9 / m',fill='white')
            canvas.paste(panel(c,v,False),(x,32))
            draw.text((x+12,650),'Side view    y = 0.125 m     |     arrows: local transport velocity',fill='white')
            canvas.paste(panel(c,v,True),(x,672))
        writer.send(canvas.tobytes())
    writer.close()
    reader=ff.read_frames(str(dest/'flow.mp4'));next(reader);assert sum(1 for _ in reader)==71
    np.savetxt(dest/'flow.csv',rows,delimiter=',',header='model_0C_1D,frame,phase,n,uniform_mae,local_mae',comments='')
    a=np.array(rows)
    for k in (0,1):
        for phase in (5,6,7):
            print(k,phase,np.median(a[(a[:,0]==k)&(a[:,2]==phase),-2:],0))
if __name__=='__main__':main()
