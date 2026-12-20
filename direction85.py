"""Directional correlation of detrended concentration in horizontal slices."""
from flow85 import load,phases,np,cv,dest
def length(x,m,axis,cell=.25):
    x,m=np.moveaxis(x,axis,0),np.moveaxis(m,axis,0)
    prev=1.
    for d in range(1,17):
        ok=m[d:]&m[:-d]
        if ok.sum()<200:return np.nan
        a,b=x[d:][ok],x[:-d][ok]
        r=(a*b).sum()/max(1e-12,np.sqrt((a*a).sum()*(b*b).sum()))
        if r<np.exp(-1):
            return cell*(d-1+(prev-np.exp(-1))/(prev-r))
        prev=r
    return np.nan
def direction(c,v,cell=.25,bottom=-1.):
    lo,hi=round((.5-bottom)/cell),round((3.-bottom)/cell)
    z=c[6:-6,6:-6,lo:hi].copy()
    u=v[6:-6,6:-6,lo:hi]
    # Only sectors whose local velocity agrees with the principal axis to within 15 degrees.
    m=(z>.025)&(-u[...,0]>3.732*abs(u[...,1]))
    for k in range(z.shape[-1]):
        z[:,:,k]-=cv.GaussianBlur(z[:,:,k],(0,0),1.25/cell)
    a,b=[length(z,m,k,cell) for k in (0,1)]
    return m.mean(),a,b,a/b
if __name__=='__main__':
    rows=[]
    for j,k in enumerate('cd'):
        for i in range(0,211,3):rows.append([j,i,phases[i],*direction(*load(k,i))])
    np.savetxt(dest/'direction.csv',rows,delimiter=',',header='model_0C_1D,frame,phase,valid,along,cross,ratio',comments='')
    a=np.array(rows)
    for j in (0,1):
        for p in (5,6,7):print(j,p,np.nanmedian(a[(a[:,0]==j)&(a[:,2]==p),3:],0))
