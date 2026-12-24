from mstorm_common import *
import subprocess,json,concurrent.futures
def check(s):
 p=out/f'MVP-Storm-{s}.mp4'
 expected={'slow':10000,'2ms':5000}.get(s,1200)
 info=json.loads(subprocess.check_output(['ffprobe','-v','error','-threads','2','-count_frames','-show_entries','stream=nb_read_frames,width,height,avg_frame_rate,duration','-of','json',str(p)]))['streams'][0]
 print(s,info,flush=True)
 assert int(info['nb_read_frames'])==expected and info['avg_frame_rate']=='120/1'
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(check,sys.argv[1:]))
