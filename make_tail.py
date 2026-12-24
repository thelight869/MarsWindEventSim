s=open('retreat_run.py').read().replace('outputs/retreat01','outputs/tail01')
s=s[:s.index('import multi_gpu')]+'def obs(w):return (mat@w.c.flatten()).reshape(360,640)\n'+s[s.index('def save('):]
s=s[:s.index('# Fixed,')] + s[s.index('def refresh('):]
s=s.replace('        if tick>=19200:weight=local_exchange((tick+4)/1920)','')
s=s[:s.index('        if tick>=19200:')]+'        if tick%64==63:ys[r].append(obs(w))\n'+s[s.index(' for r,w in group.items():\n    data='):]
s=s.replace('cp.exchange(w.time)','0.').replace('np.load(f"outputs/sgs02/240/{i:03}.npy")','np.load(f"outputs/sgs02/240/{i:03}.npy",mmap_mode="r")[-1,0]').replace('    else:save(r,i,data)','    save(r,i,data)')
s=s[:s.index(' if i%60==0')]+''' if i==300:print("params",w.settle,w.critical,w.response,flush=True)
'''
open('tail_run.py','w').write(s)
