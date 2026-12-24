def smooth(x):
 x=max(0.,min(1.,x))
 return x*x*(3-2*x)
def wind(t):return 1-smooth((t-10)/9.75)
def supply(t):return 1-smooth((t-10)/2.5)
def exchange(t):return 1.22*smooth((t-10)/5)
