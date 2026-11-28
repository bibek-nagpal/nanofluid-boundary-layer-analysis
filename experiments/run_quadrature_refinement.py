"""Accuracy of the source-free quadrature (Proposition 3.1 formula is exact; its numerical evaluation is not):
re-evaluate the 72-case grid with the number of quadrature nodes doubled (default vs 2x nodes) and report the largest changes.
Writes results/data/quadrature_refinement.json"""
import _bootstrap  # noqa: F401  (adds src/ to sys.path)
from repo_paths import DATA, FIGURES, VERIFY  # noqa: F401
import json
from sourcefree_quadrature import w1_flow, w2_flow, nu_and_elasticity
phi = 0.03; f1, L1 = w1_flow(phi); f2, L2 = w2_flow(phi)
dN = dE = 0.0
for cfg, (fl, L, n0) in (("W1", (f1, L1, 160001)), ("W2", (f2, L2, 480001))):
    for Pr in (0.7, 2.0, 6.2, 15.0):
        for Ra in (0.0, 0.5, 2.0):
            for A6 in (1.05, 1.3, 1.8):
                a = nu_and_elasticity(cfg, fl, L, A6, Ra, Pr, phi, n=n0); b = nu_and_elasticity(cfg, fl, L, A6, Ra, Pr, phi, n=2 * n0 - 1)
                dN = max(dN, abs(a[0] - b[0])); dE = max(dE, abs(a[1] - b[1]))
out = dict(max_abs_change_Nu=dN, max_abs_change_elasticity=dE)
json.dump(out, open(DATA / "quadrature_refinement.json", "w"), indent=1); print(out)
