import json
from pathlib import Path
from src.inlet import plan_inlet
c=json.loads(Path('configs/volume85d.json').read_text())
r=json.loads(Path('configs/volume8-run.json').read_text())
e=r['experiments'][0]
e['seconds']=10
c=plan_inlet(c,[f['direction'] for f in e['schedule']])
c['interactive_controls'][1]=180
c['lateral_inlet']=True
print(c['volume']['hi'],c['dust'])
Path('configs/volume86.json').write_text(json.dumps(c,indent=2))
Path('configs/volume86-run.json').write_text(json.dumps(r,indent=2))
