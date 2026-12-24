# Run the same IEBCS update on a dense, strictly positive sensor image.
# The original integer arrays index every pixel in row-major order.
from pathlib import Path
import sys
src=Path('mstorm_base.py').read_text()
src=src.replace('s=DvsSensor', '''import inspect,textwrap,dvs_sensor
body=textwrap.dedent(inspect.getsource(DvsSensor.update))
start=body.index("    ind = np.where(img > 0)")
stop=body.index("    img_l[ind]",start)
body=body[:start]+"    assert img.min()>0\\n    ind = (...,)\\n"+body[stop:]
scope=dict(vars(dvs_sensor))
exec(body,scope)
DvsSensor.update=scope['update']
op.opacity=lambda *args:np.zeros_like(depth,dtype='f')
_,background=op.composite(rgb,hdr.copy(),depth,[1],None)
s=DvsSensor''')
src=src.replace('_,linear=op.composite(rgb,hdr.copy(),depth,[1],None)','''a3=alpha[...,None]
    scatter=np.exp(-op.scatter_loss*a3**2) if op.scatter_loss else 1.
    linear=background+(scatter*op.radiance-background)*a3
    if j%128==0:assert np.array_equal(linear,op.composite(rgb,hdr.copy(),depth,[1],None)[1])''')
src=src.replace("light{rate}","denseLight{rate}").replace("IEBCS{rate}","denseIEBCS{rate}")
exec(src)
