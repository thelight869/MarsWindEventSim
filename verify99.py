from test99 import *
import flux99
v=build()
gpu98.project=mg99.Solver(v.open,.125)
a=T.load(root/'high01/chk150.pt',map_location='cuda')
v.time=a['time'];v.pressure=a['pressure'];v.c=a['c'];v.loads=a['loads']
v.refresh(6.8,180);flux99.prepare(v)
print('div',v.div)
for closed in (False,True):
 c=v.c.clone();bud=v.budget.clone()
 v.advance(.01,0,-1,closed)
 ref=v.c.clone();b=v.budget.clone()
 v.c=c;v.budget=bud
 flux99.advance(v,.01,0,-1,closed)
 print('err',(v.c-ref).abs().max(),v.budget-b)
 T.testing.assert_close(v.c,ref,rtol=1e-5,atol=1e-6)
 T.testing.assert_close(v.budget,b,rtol=1e-5,atol=1e-6)
