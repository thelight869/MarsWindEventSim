from export8 import *
out=Path('outputs/inlet86')
out.mkdir(exist_ok=True)
def frame(v,i):
    return Image.open(Path('outputs')/v/'gust_front/preview_frames'/f'{i:06d}.png').convert('RGB')
def run():
    for key,count in [('entry',211),('rgb-events',301)]:
        size=(1280,784 if key=='entry' else 392)
        writer=ff.write_frames(str(out/(key+'.mp4')),size,fps=30,codec='libx264',quality=8,macro_block_size=1)
        writer.send(None)
        for i in range(count):
            img=Image.new('RGB',size,'#11181c')
            if key=='entry':
                for j,v in enumerate(('volume85d','volume86')):
                    x=j*640
                    label=['V8.5 D','V8.6'][j]
                    draw=ImageDraw.Draw(img)
                    draw.text((x+12,8),f'{label}      RGB      {i/30:.2f} s',fill='white')
                    img.paste(frame(v,i).crop((0,31,640,391)),(x,32))
                    t=np.load(Path('outputs')/v/'gust_front/optical_depth'/f'{i:06d}.npy').astype('f')
                    heat=cv.applyColorMap(np.clip(t*255/.5,0,255).astype('uint8'),cv.COLORMAP_INFERNO)
                    draw.text((x+12,400),'Optical depth    0 - 0.5   (bright values clipped)',fill='white')
                    img.paste(Image.fromarray(heat[:,:,::-1]),(x,424))
                if i in (30,50,65):img.resize((800,490)).save(out/f'entry{i}.jpg',quality=95)
            else:img.paste(frame('volume86',i))
            writer.send(img.tobytes())
        writer.close()
        reader=ff.read_frames(str(out/(key+'.mp4')));next(reader)
        assert sum(1 for _ in reader)==count
        print(key,count)
if __name__=='__main__':run()
