from compare5 import *
table=np.genfromtxt(root/'four-models.csv',delimiter=',',names=True)
base=np.genfromtxt(root/'lag-comparison.csv',delimiter=',',names=True)
assert np.all(base['second']==table['second'])
def draw(frame,text,pos,color=(235,235,235),size=.56):
 cv.putText(frame,text,pos,cv.FONT_HERSHEY_SIMPLEX,size,color,1,cv.LINE_AA)
def render():
 writer=ff.write_frames(str(root/'aligned7.mp4'),(1280,828),fps=15,codec='libx264',quality=8,pix_fmt_in='bgr24',macro_block_size=1)
 writer.send(None)
 with open(root/'aligned7.csv','w',newline='') as f:
  log=csv.writer(f);log.writerow(['video_frame','csv_line','clip','second','bin','sim_bin','status','v4','v7'])
  for j,k in enumerate(['1152','1125','1156','1157']):
   ref=read(k).reshape(-1,59,9)
   q=int(np.argmax(ref[:,:,-1].sum(1)))
   s=ref[q,0,0]
   ids=np.where((table['clip']==int(k))&(abs(table['second']-s)<.001))[0]
   assert len(ids)==59
   d=dv.io.MonoCameraRecording(str(Path(__import__('os').environ['MARS_AEDAT_ROOT'])/str(np.load(root/(k+'.npz'))['source'])))
   aps=[]
   while d.isRunning():
    a=d.getNextFrame()
    if a is None:break
    t=a.timestamp/1e6
    if t>s+.55:break
    if t>=s-.55:aps.append((t,a.image.copy()[33:227]))
   real=list(pairs(k))[q][2]
   gain=min(3,98/np.mean(aps[0][1]))
   for i in range(60):
    n=(q%4)*60+i
    r=table[ids[min(58,i)]]
    assert int(r['sim_second'])==q%4 and int(r['sim_frame'])==min(i,58)
    ok=i<59 and np.isfinite(r['fine7_score'])
    status='matched' if ok else 'end of clip' if i==59 else 'insufficient evidence'
    log.writerow([j*60+i,ids[i]+2 if i<59 else '',k,s,i,n,status,*([r['west4_score'],r['fine7_score']] if ok else ['',''])])
    frame=np.full((828,1280,3),(26,20,16),np.uint8)
    draw(frame,f'DUST MOTION   /   6-8 m/s      + ON   /   - OFF       0.25x       {k}  |  bin {i+1:02d} / 60',(16,29),size=.68)
    g=cv.convertScaleAbs(min(aps,key=lambda z:abs(z[0]-(s-.5+(i+.5)/60)))[1],alpha=gain)
    h=np.zeros_like(g);h[real[i,:,:,0]>0]=[255,255,0];h[real[i,:,:,1]>0]=[0,0,255]
    for row,(m,title,color) in enumerate([('','Measured APS + events',(186,232,251)),('west4','V4   /   reversed',(191,174,253)),('fine7','V7   /   finer dust',(176,235,123))]):
     y=48+row*260
     img=np.hstack([g,h]) if not m else cv.imdecode(np.fromfile(root/m/'gust_front/preview_frames'/f'{n+1:06}.png',np.uint8),1)[31:]
     frame[y:y+252,:896]=cv.resize(img,(896,252))
     v=m+'_' if m else ''
     draw(frame,title,(920,y+32),color,.72)
     draw(frame,f"{(base[ids[min(i,58)]] if m=='west4' else r)[v+'wind']:.2f} m/s    "+('EVIS' if m else f'gain {gain:.1f}x'),(920,y+64))
     if ok:
      item=base[ids[i]] if m=='west4' else r
      dx,dy=item[v+'dx'],item[v+'dy']
      draw(frame,f"dx {dx:+.0f}    dy {dy:+.0f} px / 16.7 ms",(920,y+101))
      cv.line(frame,(935,y+160),(1250,y+160),(64,60,56),1)
      cv.arrowedLine(frame,(1095,y+160),(1095+int(3.6*dx),y+160+int(3.6*dy)),color,3,cv.LINE_AA,tipLength=.24)
      draw(frame,f"Similarity   {r[v+'score']:.1%}" if m else 'Reference displacement',(920,y+228),color,.66)
     else:draw(frame,status,(920,y+160),size=.66)
    writer.send(frame.tobytes())
    if ok and j==0:cv.imwrite('aligned7-check.jpg',cv.resize(frame,(800,518)))
 writer.close()
 reader=ff.read_frames(str(root/'aligned7.mp4'));print(next(reader));assert sum(1 for _ in reader)==240
if __name__=='__main__':render()
