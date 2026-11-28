"""Far-field consistency of Sandeep et al.'s configuration.
(1) Momentum: curved stagnation flow with F'(inf)=1 -> F''(0) depends on the truncation length L.
(2) Energy: non-decaying sources A3*Br*M*F'^2 and (A1A6/A2)*A*F' in the free stream (F'->1)
    -> H ~ -(S_inf/(A5 Pr)) ln xi, so Nu drifts like  dNu/dlnL ~ -Nu0 * S_inf/(A5 Pr).
Outputs CSV + figure."""
import _bootstrap  # noqa: F401  (adds src/ to sys.path)
from repo_paths import DATA, FIGURES, VERIFY  # noqa: F401
import numpy as np, json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from curved_bvp import Params, solve_collocation, solve_chebyshev, property_ratios
from flat_bvp import solve_flat
out={}
Ls=[5,7.5,10,15,20,30,40,60,80]
# (1) momentum, pure hydrodynamics
mom={}
for K in [1.0,5.0,20.0]:
    vals=[]
    for L in Ls:
        o,_=solve_collocation(Params(kappa=K,lam=3.,Finf=1.,c_ue=1.,energy=False),L=L,tol=1e-9)
        vals.append(o['F2_0'] if o['status']==0 else np.nan)
    mom[K]=vals
flatm=[solve_flat(dict(lam=3.),L=L)[0]['F2_0'] for L in Ls]
out['momentum']=dict(L=Ls,curved={str(k):v for k,v in mom.items()},flat=flatm)
# (2) energy, flat stagnation, Gr=0 (decoupled)
pr=property_ratios(0.02); A6=1.2; Ra=0.5; Pr=3.0; M=1.0
base=dict(**pr,A6=A6,Ra=Ra,Pr=Pr,M=M,lam=3.,S=0.5,Gr=0.)
cases={"free-stream sources (Br=0.1, A=0.01)":dict(Br=0.1,A=0.0+0.01,B=0.0),
       "no free-stream sources (Br=0, A=0)":dict(Br=0.,A=0.,B=0.0)}
en={}
for name,c in cases.items():
    en[name]=[solve_flat(dict(base,**c),L=L,tol=1e-10)[0]['Nu'] for L in Ls]
Nu0=solve_flat(dict(base,Br=0.,A=0.,B=0.),L=40)[0]['Nu']
Sinf=pr['A3']*0.1*M+pr['A1']*A6/pr['A2']*0.01
pred_slope=-Nu0*Sinf/(pr['A5']*Pr)
v=np.array(en["free-stream sources (Br=0.1, A=0.01)"]); lnL=np.log(Ls)
meas_slope=np.polyfit(lnL[3:],v[3:],1)[0]
out['energy']=dict(L=Ls,cases=en,Nu0=Nu0,S_inf=Sinf,predicted_dNu_dlnL=pred_slope,measured_dNu_dlnL=meas_slope)
json.dump(out,open(DATA / 'wellposedness.json','w'),indent=1)
print(json.dumps(out,indent=1))
# (diagnostic figure omitted; the paper's Fig. 6 is drawn by make_figures_part1.py)
