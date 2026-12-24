from th01common import *
import json,hashlib
np.savez_compressed(root/'regions.npz',**regions)
with (out/'TH-metrics.csv').open('w') as f:
 for c in codes:
    rows=(root/str(c)/'stats.csv').read_text().splitlines()
    assert len(rows)==1+len(periods)*14
    print('\n'.join(rows[int(c!=24):]),file=f)
    with np.load(root/str(c)/'events.npz') as v:
        times=v['t']
        assert np.all(np.diff(times)>=0)
        for slow in [0,1]:
            mode='2ms' if slow else 'full'
            ends=clock(slow)[1]
            with np.load(root/str(c)/(mode+'.npz')) as w:
                assert np.array_equal(w['ends'],ends)
                assert np.array_equal(np.cumsum(w['events']),times.searchsorted(ends,'right'))
                assert w['events'].sum()==len(times)
    print(c,len(times),'pass')
for mode,n in [('full',1200),('2ms',5000)]:
 path=out/f'MVP-Storm-TH-{mode}.mp4'
 info=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,avg_frame_rate,duration,nb_read_frames','-of','json',str(path)]))['streams'][0]
 print(mode,info)
 assert (info['width'],info['height'],info['avg_frame_rate'],int(info['nb_read_frames']))==(1920,840,'120/1',n)
 assert abs(float(info['duration'])-n/120)<.00001
