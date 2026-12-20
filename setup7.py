import json
from pathlib import Path
p=Path('outputs/motion4')
c=json.loads((p/'band6.json').read_text())
c['dust']['capacity']=6000
d=c['dynamics']
d['background_inflow'].update(height_range_m=[.12,3.2],ribbon_fraction=.60)
d['field'].update(turbulence_length_m=1.75,turbulence_period_s=1.6)
o=c['camera']['aerosol']
o.update(parcel_sigma_m=[.064,.023,.095],parcel_optical_depth=.035)
o['filaments'].update(length_m=.032,width_m=.004,peak_optical_depth=.062)
(p/'fine7.json').write_text(json.dumps(c,indent=2))
