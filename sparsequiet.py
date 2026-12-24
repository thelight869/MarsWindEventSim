from pathlib import Path
exec(Path('mstorm_base.py').read_text().split('events=[]')[0])
q=np.load('outputs/sparse01/all.npz')['counts']==0
op.opacity=lambda *args:np.zeros_like(depth,dtype='f')
_,B=op.composite(rgb,hdr.copy(),depth,[1],None)
B=B[q];w=np.array([.2126,.7152,.0722],'f')
plus=s.cur_th_pos[q];minus=s.cur_th_neg[q]
print('quiet',q.sum(), 'threshold',plus.mean(),minus.mean(),flush=True)
j=0
for i in range(301):
 alpha=-np.expm1(-np.load(d/f'{i:03}.npy')[:,q])
 a=alpha[...,None]
 g=(B+(np.exp(-op.scatter_loss*a**2)*op.radiance-B)*a)@w
 for b in g:
    light=b.astype(float)*1e4;v=np.log(1+light);t=round(j*1e6/1920)
    if j==0:
        ref=v;cur=v.copy();p=v.copy();m=v.copy()
    else:
        cur+=(v-cur)*(1-np.exp(-(t-prev)/(s.tau*1e3/(light+1))))
        p=np.maximum(cur,p);m=np.minimum(cur,m)
    j+=1;prev=t
print('full span >=.24',((p-m)>=.24).sum(),'one direction nominal',((p-ref>.24)|(ref-m>.24)).sum(),'actual threshold crossings',((p-ref>plus)|(m-ref<minus)).sum(),'max excess',np.maximum(p-ref-plus,minus-(m-ref)).max())
