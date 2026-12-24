from base98 import *
for h,name,tag,n in [(.5,'ref02','ref',301),(.25,'fine01','fine',7)]:
 s=np.genfromtxt(root/name/'run.csv',names=True,delimiter=',')
 assert np.array_equal(s['frame'],np.arange(301)) and np.min(s['min'])>=0 and np.max(s['rel'])<.01
 assert np.isfinite(s['bad']).sum()==n and np.nansum(s['bad'])==0
 b=next(x for x in csv.DictReader(open('docs/storm-reference/results97/budget.csv')) if x['group']==tag)
 np.testing.assert_allclose([s['inventory'][-1],s['added'][-1],np.median(s['div_after'])],list(map(float,[b['final_mass'],b['added'],b['median_div']])),rtol=1e-5,atol=1e-6)
 cpu=np.array([float(x.split()[2]) for x in open('logs/cpu98') if float(x.split()[0])==h])
 print(h,'cpu/gpu 0:7',cpu.sum(),s['step_s'][:7].sum(),cpu.sum()/s['step_s'][:7].sum())
 assert len(cpu)==7 and cpu.sum()>s['step_s'][:7].sum()
 assert float(open('logs/full-'+name).readlines()[1].split()[1])<.01
a=np.loadtxt('logs/check98')
assert a.shape==(2,4) and list(a[:,0])==[151,271] and a[:,3].sum()==0
print('PASS')
