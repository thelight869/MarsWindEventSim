from calm_profile import smooth,supply
def wind(t):return 1-smooth((t-10)/9.75)
def exchange(t):return 2.25*smooth((t-10)/1.6)
def front(t):
 s=max(0,t-10)
 return -36+12*s-.35*s*s
def advtime(t):
 v=min(1,max(0,(t-10)/9.75))
 return min(t,10)+9.75*(v-v**3+.5*v**4)
