from v10common import *
def read(p):
 return np.genfromtxt(p,delimiter=',',names=True,dtype=None,encoding='utf8',invalid_raise=False)
def partial():
 for r in rates:
    a=read(folder(r)/'denseLight1920.csv')
    print(r,round(a['us'][-1]/1e6,2),[(l,h,int(x['count'].sum()),int(x['centerEvents'].sum()),round(float(x['center'].mean()),6)) for l,h in [(2.7,3.3),(4,6),(6.8,7.3)] if a['us'][-1]>=h*1e6 for x in [a[(a['us']>l*1e6)&(a['us']<=h*1e6)]]])
def verify():
 with open(base/'physics.csv','w') as f:
    w=csv.writer(f);w.writerow('Hz,n,maxPost,maxRatio,maxBudgetError,finalMass,minOpacity4to6,corrections,meanVelocityIncrement'.split(','))
    for r in rates[1:]:
        hi=r if r>=480 else 4*r
        p=read(base/f'project{hi}-0.csv')
        assert np.array_equal(p['tick'],np.arange(0,19200,1920//hi))
        p=p[::hi//r]
        q=read(folder(r)/'run0.csv')
        assert np.array_equal(q['frame'],np.arange(1,301))
        a=read(folder(r)/'denseLight1920.csv')
        assert len(a)==19200
        assert (p['post']<=.001).all() and (p['post']/p['pre']<=.001).all() and q['rel'].max()<.0001
        v=[r,len(p),p['post'].max(),(p['post']/p['pre']).max(),q['rel'].max(),q['mass'][-1],a['center'][7679:11520].min(),p['cycles'].sum(),p['incrementRMS'][1:].mean() if r==hi else '']
        w.writerow(v);print(*v)
 a=read(base/'project480-0.csv');b=read(base/'project960-0.csv')[::2]
 print('common tick rms diff',max(abs(a['velocityRMS']-b['velocityRMS'])),max(abs(a['post']-b['post'])))
 with open(base/'metrics.csv','w') as f:
    for r in rates:
        rows=(base/f'scores{r}.csv').read_text().splitlines()
        assert len(rows)==56
        f.write('\n'.join(rows if r==30 else rows[1:])+'\n')
if __name__=='__main__':
 if len(sys.argv)>1:verify()
 else:partial()
