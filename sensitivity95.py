from cross95 import *
def cc(m):
    n=m.sum()
    if n==0:return [0,np.nan,np.nan]
    sizes=cv.connectedComponentsWithStats(m.astype('uint8'),connectivity=8)[2][1:,4]
    return [n,(sizes==1).sum()/n,sizes.max()/n]
rows=[]
for p in sorted(out.glob('1???.npz')):
    a=np.load(p)
    for i in range(0,len(a['ids'])-1,6):
        pair=a['ids'][i:i+2]
        rgb=np.stack([np.array(Image.open(f'outputs/event94/rgb/{j:05d}.png')) for j in pair])
        tau=np.stack([np.load(f'outputs/native94/{j:05d}.npz')['tau'] for j in pair])
        aps=gray(a['aps'][i:i+2])
        for label,z in [('native',np.log(gray(rgb)+1e-4)),('local_tau',tau),('aps',np.log(aps+1e-4)),('blur_aps',np.log(np.stack([cv.GaussianBlur(v,(5,5),.8) for v in aps])+1e-4)),('sim',np.log(gray(a['sim'][i:i+2])+1e-4))]:
            d=z[1]-z[0];v=d-d.mean()
            rho=((v[:,1:]*v[:,:-1]).mean()+(v[1:]*v[:-1]).mean())/(2*v.var()+1e-15)
            n=round(d.size*800/67124)
            m=abs(d);rank=(m>=np.partition(m.ravel(),-n)[-n])&(m>0)
            rows.append([p.stem,i,label,rho,*cc(rank)])
with open(out/'sensitivity.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow('clip i label rho active iso largest'.split());w.writerows(rows)
for k in sorted(set(z[2] for z in rows)):
 q=[z[3:] for z in rows if z[2]==k and int(z[0])>=1125]
 print(k,len(q),np.round(np.nanmedian(q,axis=0),4))
