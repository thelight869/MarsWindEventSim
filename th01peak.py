from th01stats import *
for c in codes:
 e,t=get(c)
 for dt in (8333,2000):
    l,h=t.searchsorted([3000000-dt,3000000],side='right')
    q=e[l:h];X=q['x'].astype(int);Y=q['y'].astype(int)
    mode='full' if dt==8333 else '2ms'
    z=np.load(root/str(c)/(mode+'.npz'));i=z['ends']==3000000
    assert z['events'][i][0]==len(q)
    for r in ['all','near','rock','ring']:
        v=regions[r][Y,X]
        a=counts(X[v],Y[v])
        assert np.array_equal(a,z[r][i][0])
        print(c,dt,r,v.sum(),*a[:2])
