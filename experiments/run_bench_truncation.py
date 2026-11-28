"""Curved stretching-sheet benchmark: -(F''(0)-1/K) versus truncation length L (pure hydrodynamics)."""
import _bootstrap  # noqa: F401  (adds src/ to sys.path)
from repo_paths import DATA, FIGURES, VERIFY  # noqa: F401
import json
from curved_bvp import Params, solve_collocation, solve_chebyshev
Ls=[6,8,10,12,15,20,30,40,60,80,120]; out={}
for K in (5,10,30):
    vals=[]; g=None
    for L in Ls:
        o,s=solve_collocation(Params(kappa=K,lam=1.,Finf=0.,c_ue=0.,energy=False),L=L,tol=1e-10,guess=g,n0=600)
        g=(s.x,s.y); vals.append(-o['Cf'])
    c,_=solve_chebyshev(Params(kappa=K,lam=1.,Finf=0.,c_ue=0.,energy=False),L=10,N=80)
    out[K]=dict(L=Ls,Cs=vals,cheb_L10=-c['Cf'])
    print(K,[round(v,6) for v in vals],'cheb L=10',round(-c['Cf'],6))
json.dump(dict(data=out,ref_common={"5":1.15763,"10":1.07349,"30":1.02353},ref_rosca_pop={"5":1.15076,"10":1.07172,"30":1.02315},
               note="reference values as tabulated in Dawar et al. (2024) Table 2"),open(DATA / 'curved_sheet_truncation.json','w'),indent=1)
