from th01common import *
a=np.genfromtxt(folder(240)/'denseLight1920.csv',delimiter=',',names=True)
with open(root/'contrast.csv','w') as f:
 w=csv.writer(f);w.writerow(['period','roi','mean_center_opacity','median_log_range','p95_log_range','pct_under005','pct_under010','pct_under024'])
 for period in ['gust','dense','7s']:
    L,H=periods[period];low=round(L*1920/1e6);high=round(H*1920/1e6)
    mn=np.full((360,640),np.inf);mx=np.zeros_like(mn)
    for i in range((low-1)//64+1,(high-1)//64+2):
        path=root/f'g{i:03}.npy';waitfile(path);s=64*(i-1)+1
        z=np.load(path)[max(0,low-s):high+1-s]
        mn=np.minimum(mn,z.min(0));mx=np.maximum(mx,z.max(0))
    delta=np.log1p(mx*1e4)-np.log1p(mn*1e4)
    for r in ['central','near','rock','ring']:
        v=delta[regions[r]]
        w.writerow([period,r,a['center'][low:high].mean() if r=='central' else '',np.median(v),np.percentile(v,95),*[(v<c).mean()*100 for c in [.05,.1,.24]]])
