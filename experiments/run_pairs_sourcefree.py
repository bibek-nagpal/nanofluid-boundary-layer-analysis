"""Sphere-cylinder differences in k_nf and Nu for all closure pairings, source-free energy equation (Br=A=B=0),
Nu by exact quadrature with analytic far-field tail (sourcefree_quadrature.py). W1 and W2, Pr=6.2, Ra=0.5."""
import _bootstrap  # noqa: F401  (adds src/ to sys.path)
from repo_paths import DATA, FIGURES, VERIFY  # noqa: F401
import json, numpy as np
from closures import closure_value
from sourcefree_quadrature import w1_flow, w2_flow, nu_and_elasticity

R_FE = 6.0 / 0.613; G0, HA0 = 3.0, 0.1; PR, RA = 6.2, 0.5
PAIRINGS = {
    "Murshed (corrected) vs Murshed 2-D": ("murshed_sph", "murshed_cyl"),
    "Murshed (printed) vs Murshed 2-D": ("murshed_sph_printed", "murshed_cyl"),
    "Coated sphere vs coated aligned cylinder": ("coated_sph", "coated_cyl_transverse"),
    "Maxwell vs Rayleigh 2-D": ("maxwell", "rayleigh2d"),
    "Hamilton-Crosser n=3 vs n=6": ("maxwell", "hc6"),
    "Maxwell vs random cylinders": ("maxwell", "random_cyl"),
    "Coated sphere vs coated random cylinders": ("coated_sph", "coated_cyl_random"),
}
phis = [0.005, 0.01, 0.02, 0.03, 0.04, 0.05]
out = {"phi": phis, "Pr": PR, "Ra": RA, "cases": {}}
for cfg, flowf in (("W1", w1_flow), ("W2", w2_flow)):
    flows = {phi: flowf(phi) for phi in phis}
    res = {}
    for name, (s, c) in PAIRINGS.items():
        rows = []
        for phi in phis:
            fl, L = flows[phi]
            ks = closure_value(s, phi, R_FE, G0, HA0); kc = closure_value(c, phi, R_FE, G0, HA0)
            ns = nu_and_elasticity(cfg, fl, L, ks, RA, PR, phi)[0]; nc = nu_and_elasticity(cfg, fl, L, kc, RA, PR, phi)[0]
            rows.append(dict(phi=phi, k_sph=ks, k_cyl=kc, dk_pct=100 * (ks - kc) / kc, Nu_sph=ns, Nu_cyl=nc, dNu_pct=100 * (ns - nc) / nc,
                             ratio=(np.log(ns / nc) / np.log(ks / kc))))
        res[name] = rows
    out["cases"][cfg] = res
json.dump(out, open(DATA / "pairs_sourcefree.json", "w"), indent=1, default=float)
for cfg in ("W1", "W2"):
    print(cfg)
    for name, rows in out["cases"][cfg].items():
        r = rows[-1]; print(f"  {name:45s} dk={r['dk_pct']:+6.2f}%  dNu={r['dNu_pct']:+6.3f}%  lnNu/lnk={r['ratio']:.3f}")
