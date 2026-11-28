"""Numerical evidence for the sign condition in Corollary 5.14 (not a proof).
Q_mu(x) = R(x) - x R'(x),  R = H_{nu-1}/H_nu  (nu = mu - 1, Hermite functions), on the grid
x = 0.05..3.00 (step 0.05), nu = -0.95..1.45 (step 0.05, nu != 0), excluding |H_nu(x)| < 1e-8.
The selected solution exp(-...) H_nu(z)/H_nu(x), z >= x, is positive iff H_nu has no zero on [x, inf);
zeros are searched on [x, 8] (H_nu(z) ~ (2z)^nu > 0 beyond the largest zero).
Writes results/data/corollary2_grid.json"""
import _bootstrap  # noqa: F401
from repo_paths import DATA
import json
import mpmath as mp

mp.mp.dps = 20
rows = []
for i in range(1, 61):
    x = mp.mpf(i) / 20
    for j in range(-19, 30):
        nu = mp.mpf(j) / 20
        if j == 0:
            continue
        Hx = mp.hermite(nu, x)
        if abs(Hx) < 1e-8:
            continue
        R = lambda z: mp.hermite(nu - 1, z) / mp.hermite(nu, z)
        Q = R(x) - x * mp.diff(R, x)
        zs = [x + k * (8 - x) / 120 for k in range(121)]
        vals = [mp.hermite(nu, z) for z in zs]
        positive = all(v * Hx > 0 for v in vals)
        rows.append(dict(x=float(x), nu=float(nu), Q=float(Q), selected_positive=bool(positive)))
pos = [r for r in rows if r["selected_positive"]]
out = dict(n_points=len(rows), n_selected_positive=len(pos), n_Q_nonpositive_where_selected_positive=sum(r["Q"] <= 0 for r in pos),
           min_Q_where_selected_positive=min(r["Q"] for r in pos),
           n_Q_nonpositive_where_selected_changes_sign=sum(r["Q"] <= 0 for r in rows if not r["selected_positive"]), rows=rows)
json.dump(out, open(DATA / "corollary2_grid.json", "w"), indent=1)
print({k: v for k, v in out.items() if k != "rows"})
