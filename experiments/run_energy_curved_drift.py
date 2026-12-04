"""Energy equation (13) on the curved stagnation configuration with the (well-behaved) printed momentum equation:
with free-stream sources the far field gives H' -> -S_inf/(A5 Pr kappa) (constant), so Nu should drift ~ linearly in L."""
import _bootstrap  # noqa: F401  (adds src/ to sys.path)
from repo_paths import DATA, FIGURES, VERIFY  # noqa: F401
import json, numpy as np
from curved_bvp import Params, solve_collocation, property_ratios
pr=property_ratios(0.02); rows={}
for name,over in [("Br=0.1,A=0.01",dict(Br=0.1,A=0.01)),("Br=0,A=0",dict(Br=0.0,A=0.0))]:
    p=Params(**pr,A6=1.2,kappa=1.0,lam=3.0,S=0.5,M=1.0,Gr=0.0,Ra=0.5,B=0.0,Pr=3.0,s_ff=-1,buoy='printed',**over)
    g=None; r=[]
    for L in [5,10,20,40,80]:
        o,sol=solve_collocation(p,L=L,tol=1e-8,guess=g,n0=600); g=(sol.x,sol.y) if o['status']==0 else g
        r.append((L,o['status'],o['Nu'])); print(name,L,o['status'],round(o['Nu'],5),flush=True)
    rows[name]=r
# Far field of (13) with F/R -> 1: A5 Pr kappa H' -> -S_inf, so H'(inf) = -S_inf/(A5 Pr kappa); D cancels.
S_inf=pr['A3']*0.1*1.0+pr['A1']*1.2/pr['A2']*0.01; kappa=1.0
slope=-S_inf/(pr['A5']*3.0*kappa)
print("far-field slope H'(inf) predicted = -S_inf/(A5 Pr kappa) =",slope)
json.dump(dict(rows=rows,predicted_Hprime_inf=slope),open(DATA / 'energy_curved_drift.json','w'),indent=1)
