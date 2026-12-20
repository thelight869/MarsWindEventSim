from report87 import *
def encode(name,size,total,rate,render):
    path=out/(name+'.mp4')
    writer=ff.write_frames(str(path),size,fps=rate,codec='libx264',quality=8,macro_block_size=1)
    writer.send(None)
    for i in range(total):
        img=render(i)
        if name=='compare' and i in (108,174,222,271):
            img.resize((900,540)).save(out/f'check{i}.jpg',quality=94)
        writer.send(img.tobytes())
    writer.close()
    reader=ff.read_frames(str(path));next(reader)
    assert sum(1 for _ in reader)==total
    print(name,total)
def compare(i):
    canvas=Image.new('RGB',(1280,768),'#101619')
    for j,k in enumerate((86,87)):
        y=j*384
        img=frame(k,i)
        label='V8.6     Baseline' if not j else 'V8.7     Multi-scale wind'
        draw=ImageDraw.Draw(canvas)
        draw.text((12,y+5),label,fill='#f0e5d5')
        draw.text((510,y+5),f'RGB     {i/30:.2f} s',fill='#b6c8cb')
        draw.text((666,y+5),'EVIS     C = 0.24',fill='#b6c8cb')
        canvas.paste(img.crop((0,31,1280,391)),(0,y+24))
    return canvas
def slices(i):
    canvas=Image.new('RGB',(1280,736),'#101619')
    draw=ImageDraw.Draw(canvas)
    for j,k in enumerate((86,87)):
        x=j*640
        draw.text((x+14,7),f'V8.{k%10}   |   RGB     {i/10:.1f} s',fill='white')
        canvas.paste(frame(k,i*3).crop((0,31,640,391)),(x,24))
        draw.text((x+14,392),'Horizontal slice   z = 1.375 m      |      extinction   0 - 0.9 / m',fill='white')
        c,v=volume(k,3*i)
        a=c[:,:,9].T[::-1]
        b=v[:,:,9,:].transpose(1,0,2)[::-1]
        heat=cv.applyColorMap(np.clip(a*255/.9,0,255).astype('uint8'),cv.COLORMAP_INFERNO)
        heat=cv.resize(heat,(590,370),interpolation=cv.INTER_NEAREST)
        for r in range(4,68,10):
            for h in range(7,118,12):
                u=b[r,h]
                cv.arrowedLine(heat,(h*5+2,r*5+2),(int(h*5+2+3*u[0]),int(r*5+2-3*u[1])),(196,224,242),1,cv.LINE_AA,tipLength=.27)
        canvas.paste(Image.fromarray(heat[26:346,:,::-1]),(x+25,416))
    return canvas
if __name__=='__main__':
    encode('compare',(1280,768),301,30,compare)
    encode('slice',(1280,736),101,10,slices)
    encode('slow',(1280,360),181,15,lambda i:Image.fromarray(np.hstack([np.asarray(frame(k,i+72))[31:,:640] for k in (86,87)])))
