import csv
from pathlib import Path
codes=['0.24','0.2','0.15','0.1','0.05']
data={}
for c in codes:
 for v in csv.DictReader(open('outputs/th01/'+str(round(float(c)*100))+'/stats.csv')):
    data[c,v['period'],v['roi'],v['window']]=v
for p,r in [('all','all'),('all','near'),('all','rock'),('all','ring'),('gust','near'),('gust','rock'),('gust','ring'),('dense','all'),('dense','central'),('dense','near'),('dense','rock'),('dense','ring'),('7s','central')]:
 print(p,r)
 for c in codes:
    a,b=[data[c,p,r,m] for m in ('full','2ms')]
    def num(x):return '-' if not x else f'{float(x):.2f}'
    print(c,a['events'],num(a['coverage_pct']),*[num(d[k]) for d in [a,b] for k in ['empty_pct','p95_largest_size','weighted_largest_pct']])
