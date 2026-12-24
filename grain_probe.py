from pathlib import Path
import numpy as np
D=Path('outputs/grain01')
for i in range(15,601,15):
 files=[D/k/'10'/f'part{i}.npy' for k in ('control','grain')]
 if not files[-1].exists() or not files[0].exists():break
 a,b=[np.load(f) for f in files]
 def count(e):return (e['y']>=240).sum()
 print(i/30,len(a),len(b),count(a),count(b),count(b)-count(a))
