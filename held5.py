from probe_dust import *
from datetime import datetime
from lag5 import evaluate,root
for i,(r,a,w) in enumerate(records()):
 if i not in [27,127,158]:continue
 rows=list(csv.reader(open(r['archive_output'],encoding='utf-8-sig')))[1:]
 ts=np.array([datetime.fromisoformat(x[0]).timestamp() for x in rows])
 wind=np.array([float(x[14] or 0) for x in rows])
 np.savez(root/f'{2000+i}.npz',source=r['event_relative'],ts=ts,wind=wind)
 evaluate(str(2000+i))
