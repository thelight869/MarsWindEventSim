from mstorm_common import *
import base64,json
d=Path('outputs/sparse01')
def enc(x):return base64.b64encode(x).decode()
samples=[]
for key,title,frame in [('gust','第一波 · 2.7–3.3 s',360),('gap','间歇 · 4–6 s',600),('dense','浓尘 · 6.8–7.3 s',846),('3s','3 s 前 33 ms',358),('7s','7 s 前 33 ms',838),('all','完整 10 s',600)]:
 a=np.load(d/(key+'.npz'));n=a['counts'];v=a['logrange']
 assert n.max()<65535
 samples.append([title,frame/120,enc((folder(240)/'rgb120'/f'{frame}.png').read_bytes()),enc(n.astype('<u2').tobytes()),enc(v.astype('<f4').tobytes())])
m=enc(np.load('outputs/mvp01/surface.npz')['material'].tobytes())
b=np.genfromtxt(d/'byframe.csv',delimiter=',',names=True)
html="""<!DOCTYPE html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>火星风沙 · 事件检查</title>
<style>*{box-sizing:border-box}body{background:#101820;color:#e0edf6;font:16px/1.55 system-ui;max-width:1410px;margin:auto;padding:2vw}h1{font-size:26px;margin:10px 0}small,b{color:#ffca86}button{font:inherit;padding:6px 12px;background:#203443;color:white;border:0;border-radius:4px;margin:3px;cursor:pointer}button.on{background:#fac78a;color:#111}main{display:grid;grid-template-columns:1fr 1fr;gap:18px}canvas{width:100%;display:block;cursor:crosshair;margin-top:6px}aside{color:#abc3d2;font-size:14px}section{background:#1b2936;padding:12px;margin:12px 0}#profile{height:108px}#out{font-variant-numeric:tabular-nums}@media(max-width:760px){main{grid-template-columns:1fr}}</style>
<small>MVP 01　/　IEBCS　·　240 Hz 风场　·　1920 Hz 光学</small>
<h1>画面里哪些地方没有触发事件？</h1>
<aside>每根柱代表一个 8.33 ms 窗口的全图事件数。橙色显示当前选段，纵轴从 0 到 10,000。</aside>
<canvas id="profile" width="1200" height="108"></canvas><div style="display:flex;justify-content:space-between"><span>0 s</span><span>5 s</span><span>10 s</span></div>
<nav></nav><section id="out"></section>
<main><div><b id="label"></b><canvas id="rgb"></canvas></div><div><b>每个像素在选段内的事件数</b><canvas id="events"></canvas><aside>深色 0　蓝色 1　青色 2–3　浅黄 4–7　橙色 ≥8</aside></div>
<div><b>对数亮度变化范围（最大值减最小值）</b><canvas id="light"></canvas><aside>深色 &lt;0.05　蓝色 0.05–0.12　青色 0.12–0.24　浅黄 ≥0.24</aside></div>
<div><b>无事件像素分布</b><canvas id="silent"></canvas><aside>深色已触发　灰蓝无事件且亮度范围 &lt;0.24　橙色无事件且范围 ≥0.24</aside></div></main>
<p>移动指针或点击任意图，四图联动。统计框为 21 × 21 像素，边缘裁切。材质按静态射线首交分类。亮度范围取自 1920 Hz 线性亮度输入的 log(1+10000Y)。0.24 是参考阈值，IEBCS 实际触发还取决于历史复位、噪声、延迟及滤波。不同选段时长不同，不宜直接比较颜色深浅。</p>
<script>
const data=DATA,series=SERIES,bytes=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0)),mat=bytes('MATERIAL'),$=s=>document.querySelector(s),cvs=['rgb','events','light','silent'].map(s=>$('#'+s)),ctx=cvs.map(c=>{c.width=640;c.height=360;return c.getContext('2d')});
let index=0,counts,levels,images=[],xx=360,yy=213;
let palette=[[11,20,28],[58,113,181],[60,210,204],[255,225,144],[255,137,67],[95,126,146]];
function paint(){if(images.length!=4)return;
ctx.forEach((c,k)=>{c.putImageData(images[k],0,0);c.strokeStyle='#ff6872';c.lineWidth=2;c.strokeRect(xx-10,yy-10,21,21)});
let z=0,n=0,sum=0,range=0;
for(let y=Math.max(0,yy-10);y<=Math.min(359,yy+10);y++)for(let x=Math.max(0,xx-10);x<=Math.min(639,xx+10);x++){let j=y*640+x;n++;sum+=counts[j];z+=counts[j]==0;range+=levels[j]}
let i=yy*640+xx;$('#out').textContent='像素 ('+xx+', '+yy+') · '+['天空','地面 / 远山','主岩石','碎石'][mat[i]]+'　'+counts[i]+' 个事件　亮度范围 '+levels[i].toFixed(4)+'　｜　框内 '+sum+' 个事件　静默像素 '+(100*z/n).toFixed(1)+'%　平均亮度范围 '+(range/n).toFixed(4)}
function select(k){index=k;images=[];document.querySelectorAll('button').forEach((b,i)=>b.className=k==i?'on':'');let a=data[k];counts=new Uint16Array(bytes(a[3]).buffer);levels=new Float32Array(bytes(a[4]).buffer);let g=$('#profile').getContext('2d');g.clearRect(0,0,1200,108);
let [l,h]=[[324,396],[480,720],[816,876],[356,360],[836,840],[0,1200]][k];series.forEach((n,i)=>{g.fillStyle=i>=l&&i<h?'#ffc580':'#5194ad';g.fillRect(i,108,1,-n*.0108)});
$('#label').textContent='RGB 定位图 · '+a[1].toFixed(3)+' s';
let im=new Image();im.onload=()=>{if(k!=index)return;ctx[0].drawImage(im,0,0);images=[ctx[0].getImageData(0,0,640,360)];for(let mode=0;mode<3;mode++){let pic=ctx[0].createImageData(640,360);for(let i=0;i<counts.length;i++){let n=counts[i],q=levels[i],v=mode===0?(n===0?0:n===1?1:n<4?2:n<8?3:4):mode===1?(q<.05?0:q<.12?1:q<.24?2:3):(n?0:q>=.24?4:5);pic.data.set(palette[v],4*i);pic.data[4*i+3]=255}images.push(pic)}paint()};im.src='data:image/png;base64,'+a[2]}
data.forEach((a,i)=>{let b=document.createElement('button');b.textContent=a[0];b.onclick=()=>select(i);$('nav').appendChild(b)});
cvs.forEach(c=>c.onpointermove=c.onpointerdown=e=>{let r=c.getBoundingClientRect();xx=Math.max(0,Math.min(639,Math.floor((e.clientX-r.left)*640/r.width)));yy=Math.max(0,Math.min(359,Math.floor((e.clientY-r.top)*360/r.height)));paint()});select(2)
</script>"""
(out/'MVP-event-inspector.html').write_text(html.replace('MATERIAL',m).replace('SERIES',json.dumps(b['events'].astype(int).tolist())).replace('DATA',json.dumps(samples)))
