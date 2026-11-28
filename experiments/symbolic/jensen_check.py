"""Check: random-orientation dilute coefficient of spheroids >= sphere for r>1 (Jensen), < for aligned L>1/3."""
import numpy as np
def Lprolate(e):  # aspect ratio e = c/a > 1, depolarisation factor along long axis
    ecc=np.sqrt(1-1/e**2); L3=(1-ecc**2)/ecc**3*(np.arctanh(ecc)-ecc); return L3,(1-L3)/2
def Loblate(e):   # e = c/a < 1
    ecc=np.sqrt(1/e**2-1); L3=(1+ecc**2)/ecc**3*(ecc-np.arctan(ecc)); return L3,(1-L3)/2
f=lambda L,r:(r-1)/(1+L*(r-1))
ok=True
for r in [1.5,9.79,65.3,654]:
    Cs=f(1/3,r)
    for e in [1.01,2,5,50,1e4]:
        L3,L1=Lprolate(e); C=(f(L3,r)+2*f(L1,r))/3; ok&=C>=Cs
    for e in [0.99,0.5,0.1,0.01]:
        L3,L1=Loblate(e); C=(f(L3,r)+2*f(L1,r))/3; ok&=C>=Cs
    print(r,'sphere',round(Cs,4),'prolate e=5',round((lambda L:(f(L[0],r)+2*f(L[1],r))/3)(Lprolate(5)),4),'needle limit',round(((r-1)+2*f(0.5,r))/3,4))
print("Jensen inequality holds in all cases:",ok)
