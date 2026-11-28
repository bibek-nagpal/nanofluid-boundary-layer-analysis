"""Benchmarks for the momentum equation (energy decoupled)."""
import _bootstrap  # noqa: F401  (adds src/ to sys.path)
from repo_paths import DATA, FIGURES, VERIFY  # noqa: F401
import numpy as np
from curved_bvp import Params, solve_collocation, solve_chebyshev
# B2: curved stretching sheet, Sajid et al. (2010) problem; reference values as tabulated in Dawar et al. (2024, Table 2)
ref = {5:1.15763,10:1.07349,20:1.03561,30:1.02353,40:1.01759,50:1.01405,100:1.00704,200:1.00356,1000:1.00079}
print("B2 curved stretching: -(F''(0)-1/K)")
print(" K    ref       colloc(L=20)  cheb(N=90,L=20)")
for K,v in ref.items():
    p=Params(kappa=K,lam=1.0,Finf=0.0,c_ue=0.0,S=0.0,energy=False)
    o1,_=solve_collocation(p,L=20,tol=1e-9)
    o2,_=solve_chebyshev(p,L=20,N=90)
    print(f"{K:5d} {v:.5f}   {-o1['Cf']:.6f}     {-o2['Cf']:.6f}   ({o1['status']},{o2['success']})")
# B1: flat stagnation-point flow over stretching sheet (Hiemenz with stretching), kappa -> large
print("B1 flat stagnation (kappa=1e6): F''(0) vs lam")
for lam in [0.0,0.5,2.0,3.0,5.0]:
    p=Params(kappa=1e6,lam=lam,Finf=1.0,c_ue=1.0,energy=False)
    o1,_=solve_collocation(p,L=12,tol=1e-9); o2,_=solve_chebyshev(p,L=12,N=80)
    print(f" lam={lam}: colloc {o1['F2_0']:.6f}  cheb {o2['F2_0']:.6f}")
