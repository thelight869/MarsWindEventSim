from event_motion import events,root
from compare84 import stats,np,csv
with open('outputs/volume84/real.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow('source window wind active right isolated largest'.split())
 for path in sorted(root.glob('1???.npz')):
    frames,u=events(path.stem)
    rows=[]
    for i in range(0,len(u)-1,2):
        if 6<=u[i]<8:
            a=stats((frames[i]+frames[i+1])>0)
            rows.append(a)
            w.writerow([path.stem,i,u[i],*a])
    if rows:print(path.stem,len(rows),np.round(np.nanmedian(rows,0),3),flush=True)
