from pathlib import Path
import time
d=Path('outputs/full99/pair01')
# Sequential readahead for the two active memory-mapped CSR products only.
buf=bytearray(2**20)
last=-1
while last<601:
    n=len((d/'observer-PS.csv').read_text().splitlines())-1
    last=max(last,n-1)
    if last>=n+3:time.sleep(.1);continue
    k=last+1
    path=d/('PS'[k%2])/f'{k//2:03}.npy'
    if not path.exists():time.sleep(.5);continue
    with path.open('rb',buffering=0) as f:
        while f.readinto(buf):pass
    last=k
    if k%30==0:print(k,flush=True)
