s=open('grain_post.py').read().replace("d=Path('outputs/grain01/control')","d=Path('outputs/retreat01')").replace("control=d;d=root/'grain'","control=d")
s=s.replace("j=0\nwith open","""j=0
for j in range(19201):
    count=lib.step(j,bed.ctypes.data,floor.ctypes.data,depth.ctypes.data,320/op.tan_half_fov,dots.ctypes.data,len(dots),stats.ctypes.data)
    assert count>=0
prior=np.loadtxt(root/'grain/counts.csv',delimiter=',',skiprows=1)
assert np.array_equal(stats,prior[300,1:6])
print('grain state counters match',stats)
j=19201
with open""").replace(" for i in range(601):",""" for line in prior[:301]:print(*line,sep=',',file=f)
 for i in range(301,601):""").replace('if j%192==0:block','if j%192==0 or j==19201:block')
open('retreat_post.py','w').write(s)
s=open('grain_sensor.py').read().replace("base=Path('outputs/grain01')/sys.argv.pop(1)","base=Path('outputs/retreat01')").replace("p=base/f'g","p=(base if i>300 else Path('outputs/grain01/grain'))/f'g")
s=s.replace('if code==24:',"""with np.load('outputs/grain01/grain/10/events.npz') as old:
    for k in 'xytp':assert np.array_equal(e[k][e['t']<10000000],old[k][old['t']<10000000])
print('identical first 10s excluding seam',flush=True)
if code==24:""")
open('retreat_sensor.py','w').write(s)
