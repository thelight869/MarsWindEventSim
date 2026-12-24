from pathlib import Path
import csv,statistics,json
d=Path('docs/storm-reference')
def rows(f): return list(csv.DictReader(f.open()))
a=rows(d/'phase-frames.csv')
assert len(a)==163
for b in rows(d/'phase-bands.csv'):
    if b['metric']=='area':
        med=statistics.median(float(i['area']) for i in a if i['phase']==b['phase'])
        assert abs(med-float(b['median']))<1e-6
        print(b['phase'],med)
d=d/'benchmarks'
limits=rows(d/'limits.csv')
assert len(limits)==18
for tag in ['92r','97ref','97fine','97avg','97coarse']:
    checks=rows(d/tag/'checks.csv')
    assert len(checks)==18
    fail=[]
    for l in limits:
        r=next(x for x in checks if x['metric']==l['metric'])
        x,y=float(r['value']),float(l['limit'])
        ok=x>=y if l['bound']=='min' else x<=y
        assert ok==(r['result']=='pass')
        if not ok:fail.append(l['metric'])
    print(tag,18-len(fail),fail)
