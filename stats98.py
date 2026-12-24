from base98 import *
import sys
for tag in sys.argv[1:]:
 d=root/tag
 a=np.genfromtxt(d/'run.csv',names=True,delimiter=',')
 print(tag,len(a), 'sec',a['step_s'].sum(),'elapsed',a['elapsed_s'][-1],'peak',a['peak_MiB'].max(),'substeps',a['n'].sum(),'min',a['min'].min(),'max rel',a['rel'].max(),'div',np.median(a['div_after']),'pre',np.median(a['div_before']),'added',a['added'][-1],'final',a['inventory'][-1])
 if np.isfinite(a['bad']).any():print('compared',np.isfinite(a['bad']).sum(),'err',np.nanmax(a['max_abs']),'bad',np.nansum(a['bad']))
 print('first 7 step times',a['step_s'][:7])
