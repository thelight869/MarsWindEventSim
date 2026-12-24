from pathlib import Path
import sys,numpy as np
sys.argv[1:]=['1920']
f=Path('hf02sense.py').read_text().replace('range(301)','range(86,89)').replace('assert j==10*rate+1','assert j==192').replace("light{rate}","verifyLight{rate}").replace("IEBCS{rate}","verifyIEBCS{rate}")
Path('outputs/hf02/check.py').write_text(f)
exec(f)
from dvs_sensor import DvsSensor
fast=Path('hf02fast.py').read_text().replace("Path('hf02sense.py')","Path('outputs/hf02/check.py')").replace('"light{rate}"','"verifyLight{rate}"').replace('"IEBCS{rate}"','"verifyIEBCS{rate}"').replace('denseLight','verifyDenseLight').replace('denseIEBCS','verifyDenseIEBCS')
exec(fast)
assert (d/'verifyLight1920.csv').read_bytes()==(d/'verifyDenseLight1920.csv').read_bytes()
a=np.load(d/'verifyIEBCS1920.npz');b=np.load(d/'verifyDenseIEBCS1920.npz')
assert len(a['t'])>0 and all(np.array_equal(a[k],b[k]) for k in 'xytp')
print('equal xytp',len(a['t']))
