"""Precise far-field tests for the curved stagnation-point formulation (pure hydrodynamics, A_i=1, Gr=0).
(a) derived (pressure-consistent) Eq.(14), M=0 and M=1; (b) printed Eq.(14).
Continuation in L. For M=1 we compare the computed far field with the asymptotic prediction
  F'(xi) - 1 ~ -(2 kappa A1/(A3 M)) ln(xi)/xi   (from 2 kappa P = R G with P ~ A1 ln R)."""
import _bootstrap  # noqa: F401  (adds src/ to sys.path)
from repo_paths import DATA, FIGURES, VERIFY  # noqa: F401
import json, numpy as np
from curved_bvp import Params, solve_collocation
out={}
for label,s_ff,M in [("derived_M0",1,0.0),("derived_M1",1,1.0),("derived_M4",1,4.0),("printed_M0",-1,0.0),("printed_M1",-1,1.0)]:
    p=Params(kappa=1.0,lam=3.0,Finf=1.0,c_ue=1.0,S=0.5,M=M,Gr=0.0,s_ff=s_ff,energy=False)
    guess=None; rows=[]
    for L in [5,10,20,40,80,160,320]:
        o,sol=solve_collocation(p,L=L,tol=1e-8,guess=guess,n0=600,max_nodes=500000)
        if o['status']==0: guess=(sol.x,sol.y)
        # far-field diagnostic at xi = L/2
        x=L/2; y=sol.sol(x); pred=-(2*1.0*1.0/(M if M>0 else np.nan))*np.log(x)/x
        rows.append(dict(L=L,status=o['status'],F2_0=float(o['F2_0']),Fp_mid_minus1=float(y[1]-1),pred_mid=float(pred) if M>0 else None))
        print(label,L,o['status'],round(o['F2_0'],5),'F\'(L/2)-1=%.4g'%(y[1]-1),('pred=%.4g'%pred if M>0 else ''),flush=True)
    out[label]=rows
json.dump(out,open(DATA / 'farfield_precise.json','w'),indent=1)
