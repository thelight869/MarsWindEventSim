from regional90 import *
def legacy():
    d=Path('outputs/volume89/gust_front')
    bg=np.load(d/'background.npz')
    depth=bg['depth']
    y,z=np.meshgrid(np.arange(-5.375,13,.25),np.arange(-.875,6,.25),indexing='ij')
    q=(np.stack([np.full_like(y,-10.),y,z],-1)-bg['eye'])@bg['basis']
    u=np.floor(320+331.37*q[...,0]/q[...,2]).astype(int)
    v=np.floor(180-331.37*q[...,1]/q[...,2]).astype(int)
    sel=(q[...,2]>0)&(u>=0)&(u<640)&(v>=0)&(v<360)
    limit=depth[v[sel],u[sel]]
    sel[sel]=(limit<=0)|~np.isfinite(limit)|(q[...,2][sel]<limit)
    a=[]
    for i in range(0,301,3):
        f=np.load(d/'volume'/f'{i:06d}.npz')
        flux=f['extinction'][0]*np.maximum(-f['velocity'][0,:,:,0].astype(float),0)*.25**2
        a.append([i/30,flux[sel].sum(),flux.sum()])
    a=np.array(a)
    print(a[a[:,1].argmax()], a[:,1].sum()/a[:,2].sum(),u[sel].min(),u[sel].max())
    np.savetxt(out/'legacy.csv',a,delimiter=',',header='time,visible_flux_proxy,total_left_flux_proxy',comments='')
if __name__=='__main__':legacy()
