from hfStats import *
R=[0,30,120,240,480]
def read(p):return np.genfromtxt(d/p,delimiter=',',names=True,dtype=None,encoding='utf-8')
def summary():
 rows=[]
 for rate in R:
    z=read(f'stats{rate}.csv')
    y=read(f'equal{rate}.csv')
    for r in z:
        if not r['ms']>33: continue
        def pick(ms):return next(j for j in z if j['ms']==ms and j['phase']==r['phase'])
        def ratio(a):return a['largestSum']/a['activeSum'] if a['activeSum'] else np.nan
        l=[rate,r['phase'],int(r['events']),int(r['roi']),r['peak1msSum']/r['events'] if r['events'] else np.nan,r['largestMedianShare'],ratio(r)]
        if r['phase']!='7s':
            v=pick(5)
            l.extend([ratio(v),v['largestMedianShare'],v['empty']/v['n'],pick(1)['empty']/pick(1)['n']])
        else:l.extend(['']*4)
        l.append(np.median(y['largest']/y['active']) if r['phase']=='all' else '')
        rows.append(l)
        if l[1] in ('all','7s','dense'):print(*[round(float(v),5) if isinstance(v,np.floating) else v for v in l])
 with open(d/'summary.csv','w') as f:
    w=csv.writer(f);w.writerow('Hz,period,events,centerEvents,peak1msFraction,L33median,L33weighted,L5weighted,L5median,empty5,empty1,L1000median'.split(','));w.writerows(rows)
if __name__=='__main__':summary()
