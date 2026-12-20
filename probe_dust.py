from pathlib import Path
import csv,sys

import dv_processing as dv,numpy as np
def records():
 for r in csv.DictReader(open(__import__('os').environ['MARS_ALIGNMENT_MANIFEST'],encoding='utf-8-sig')):
  if not r['small_pc_output'] or not Path(r['event_source']).exists():continue
  a=list(csv.reader(open(r['small_pc_output'],encoding='utf-8-sig')))[1:]
  w=np.array([float(x[8] or 0) for x in a])
  yield r,a,w
if __name__=='__main__':
 for r,a,w in sorted(records(),key=lambda z:-sum((z[2]>=6)&(z[2]<8)))[:10]:
  d=dv.io.MonoCameraRecording(r['event_source'])
  print(Path(r['event_source']).stem,d.isFrameStreamAvailable(), w.max(),sum((w>=6)&(w<8)))
