from base98 import *
with (root/'paired.csv').open('w') as f:
 w=csv.writer(f);w.writerow('grid,selection,n,first_frame,last_frame,smaller_IEBCS,largest_EV,largest_IE,median_IE_minus_EV,iso_EV,iso_IE'.split(','))
 for t in ['fine01','high01']:
    d=Path('outputs/volumeF98'+t+'/gust_front')
    a,b=[np.genfromtxt(d/(k+'-frames.csv'),names=True,delimiter=',') for k in ('IEBCS','EVIS')]
    c=(a['events']>0)&(b['events']>0)
    p=c&(a['active']>=500)&(a['active']<1500)&(b['active']>=500)&(b['active']<1500)
    for m,label in [(c,'both_active'),(p,'both_500_1499')]:
        idx=np.where(m)[0]+1
        w.writerow([t,label,len(idx),idx[0],idx[-1],(a['largest'][m]<b['largest'][m]).sum(),np.median(b['largest'][m]),np.median(a['largest'][m]),np.median(a['largest'][m]-b['largest'][m]),np.median(b['isolated'][m]),np.median(a['isolated'][m])])
