from mvp_adapter import *
import base64
from PIL import Image
from io import BytesIO
out=Path('../../outputs');d=Path('outputs/mvp01')
def b64(b):return base64.b64encode(b).decode()
def png(pic):
 b=BytesIO();Image.fromarray(pic).save(b,format='PNG');return b64(b.getvalue())
rgb,hdr,depth,op=load()
op.opacity=lambda *args:np.zeros_like(depth)
display,l=op.composite(rgb,hdr.copy(),depth,[1],None)
assert np.allclose(l,hdr,atol=2e-7)
Image.fromarray(display).save(out/'Mars-MVP-native.png')
from types import SimpleNamespace
old=SimpleNamespace(**dict(np.load('outputs/volume92/gust_front/background.npz')))
camera=json.loads((d/'camera_config.json').read_text(encoding='utf-8-sig'))
old.op=AerosolOptics(camera,camera['aerosol'])
old.op.set_view(old.eye,old.basis)
old.op.opacity=lambda *args:np.zeros_like(depth)
prior,_=old.op.composite(old.rgb,old.hdr.copy(),old.depth,[1],None)
with np.load(d/'surface.npz') as f:mat=f['material']
assert np.array_equal(mat==0,~np.isfinite(depth))
page='''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>火星地表 · 固定机位对照</title><style>
*{box-sizing:border-box}body{margin:auto;background:#151619;color:#f6e9d5;max-width:1180px;padding:3vw;font:16px/1.6 system-ui}header,footer,nav{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}h1{font-size:clamp(19px,3vw,32px);font-weight:600;margin:.35em 0}small{color:#dba981;letter-spacing:.13em}#box{position:relative;aspect-ratio:16/9;touch-action:none;cursor:ew-resize;overflow:hidden;border-radius:6px}img{position:absolute;width:100%;height:100%;pointer-events:none}#cut{position:absolute;height:100%;width:2px;background:white;left:50%;box-shadow:0 0 6px #000}label{position:absolute;background:#1a1715cf;color:white;padding:5px 12px;border-radius:4px;top:12px;left:12px;font-size:14px}input{width:100%;accent-color:#e49f6d}button{color:#ffc89f;background:#272729;border:1px solid #59544b;border-radius:4px;font:inherit;padding:4px 12px;cursor:pointer}p,footer{color:#c5beb6;font-size:14px}b{color:#eeb88f;font-weight:500}#read{font-variant-numeric:tabular-nums}</style>
<small>MARS WIND EVENT SIM　 /　 MVP 01</small>
<header><h1>火星地表 · 固定机位对照</h1><div>640 × 360　/　水平视场 88°</div></header>
<div id="box"><img id="after" src="data:image/png;base64,NEW"><img id="before" style="clip-path:inset(0 50% 0 0)" src="data:image/png;base64,OLD"><div id="cut"></div><label id="left">原背景</label><label id="right" style="left:auto;right:12px">新地形</label></div>
<input aria-label="分界线" id="slide" type="range" min="0" max="1000" value="500">
<nav><div><button onclick="split(1000)">原背景</button> <button onclick="split(500)">对照</button> <button onclick="split(0)">新地形</button></div><div id="read"></div></nav>
<p>拖动分界线比较同一视角。移动指针可读取新场景的材质和相机轴向深度。两幅图均通过实验室的无尘显示流程。天空无有限深度。</p>
<footer>世界坐标机位（0，−5.3，1.45）m　·　仅静态地表　·　未加入动态风沙</footer>
<script>
const [box,slide,before,cut,left,right]=["box","slide","before","cut","left","right"].map(id=>document.getElementById(id));
const bytes=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0)),z=new Float32Array(bytes('DEPTH').buffer),mat=bytes('MAT');
function split(v){slide.value=v;before.style.clipPath='inset(0 '+(100-v/10)+'% 0 0)';cut.style.left=v/10+'%';left.hidden=v<135;right.hidden=v>865}
function readAt(x,y){let i=x+640*y;document.querySelector('#read').textContent='新地形  ('+x+', '+y+')  ·  '+['天空','地面 / 山脊','扫描主岩','碎石'][mat[i]]+'  ·  '+(Number.isFinite(z[i])?z[i].toFixed(2)+' m':'—')}
function move(e){let r=box.getBoundingClientRect(),u=Math.max(0,Math.min(1,(e.clientX-r.left)/r.width)),v=Math.max(0,Math.min(1,(e.clientY-r.top)/r.height));readAt(Math.min(639,Math.floor(640*u)),Math.min(359,Math.floor(360*v)));if(e.buttons||e.type=='pointerdown')split(1000*u)}
box.onpointerdown=e=>{box.setPointerCapture(e.pointerId);move(e)};box.onpointermove=move;slide.oninput=()=>split(+slide.value);readAt(360,214)
</script>'''
# Use unique tokens so binary data cannot be accidentally replaced.
import re
values={'DEPTH':b64(depth.astype('<f4').tobytes()),'MAT':b64(mat.tobytes()),'OLD':png(prior),'NEW':png(display)}
(out/'Mars-MVP-compare.html').write_text(re.sub('DEPTH|MAT|OLD|NEW',lambda a:values[a.group()],page))
