import zipfile,hashlib
from pathlib import Path
base=Path('outputs/th01');out=Path('../../outputs')
files=list(Path('.').glob('th01*.py'))+list(Path('.').glob('th01*.sh'))+list(Path('logs').glob('th01*'))+[base/p for p in ['regions.npz','timeline.npy','inputs.sha256','contrast.csv']]+[Path(p) for p in ['mstorm_common.py','mstorm_view.py','mvp_adapter.py','view99.py','hfStats.py','src/events.py','src/aerosol.py','outputs/mvp01/camera_config.json','memory/tasks/th01.md','memory/tasks/th01-method.md','memory/tasks/th01-intro.md','memory/tasks/th01-report.md']]
for c in ['24','20','15','10','5']:
 files.extend([base/c/p for p in ['events.npz','stats.csv','full.npz','2ms.npz']])
def digest(p):
 return hashlib.sha256(p.read_bytes()).hexdigest()
z=out/'TH-evidence.zip'
with zipfile.ZipFile(z,'x') as f:
 for p in files:f.write(p,p.as_posix())
 f.writestr('SHA256SUMS',''.join(f'{digest(p)}  {p}\n' for p in files))
with zipfile.ZipFile(z) as f:assert f.testzip() is None
(out/'TH-SHA256SUMS.txt').write_text(''.join(f'{digest(p)}  {p.name}\n' for p in sorted(out.glob('*TH-*')) if p.name!='TH-SHA256SUMS.txt'))
print('verified',z.stat().st_size)
