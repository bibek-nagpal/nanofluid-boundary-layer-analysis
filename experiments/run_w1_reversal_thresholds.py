"""Continuous reversal thresholds for the selected W1 problem (lambda = 3, S = 0.5, M = 1, phi = 0.03,
A6 = 1.15, Ra = 0.5), under the two control conditions:
   fixed B : the heating coefficient is proportional to k_nf (Sandeep et al.'s parameterization)
   fixed C : fixed dimensional heating coefficient, C = A1*A6*B/A2 held constant (B scales as 1/A6)
For each Pr: principal eigenvalue q1 -> critical B_c; scan 0 < B < B_c for sign changes of dNu/dA6
(central difference, relative step 1e-4) and refine by Brent's method. Robin far-field condition at L = 12,
checked at L = 16. Writes results/data/w1_reversal_thresholds.json
"""
import _bootstrap  # noqa: F401  (adds src/ to sys.path)
from repo_paths import DATA, FIGURES, VERIFY  # noqa: F401
import json, numpy as np
from scipy.optimize import brentq
from scipy.linalg import eigh_tridiagonal
from curved_bvp import property_ratios
from sourcefree_quadrature import w1_flow
import w1_selected as W1

A6, Ra, PHI = 1.15, 0.5, 0.03
pr = property_ratios(PHI); fl, Lf = w1_flow(PHI)


def q1(Pr, h=0.005, L=12.0):
    eps = pr['A5'] * Pr / (A6 + Ra); x = np.arange(h, L, h); ff = fl.sol(x)[0]; fp = fl.sol(x)[1]
    V = eps * fp / 2 + eps ** 2 * ff ** 2 / 4
    return float(eigh_tridiagonal(2 / h ** 2 + V, -np.ones(len(x) - 1) / h ** 2, select='i', select_range=(0, 0))[0][0])


def slope(B, Pr, mode, L=12.0, h=1e-4):
    a, b = A6 * (1 + h), A6 * (1 - h)
    Ba, Bb = (B, B) if mode == "B" else (B * A6 / a, B * A6 / b)
    return (W1.thermal(a, Ba, Pr, L)['Nu'] - W1.thermal(b, Bb, Pr, L)['Nu']) / (2 * A6 * h)


out = []
for Pr in (1.0, 1.5, 2.0, 3.0, 4.0, 6.2):
    lam = q1(Pr); Bc = lam * (A6 + Ra) * pr['A2'] / (pr['A1'] * A6)
    Bmax = min(0.98 * Bc, 12.0); grid = np.linspace(0.0, Bmax, 50)
    row = dict(Pr=Pr, q1=lam, B_c=Bc, scanned_up_to=Bmax)
    for mode in ("B", "C"):
        s = [slope(b, Pr, mode) for b in grid]; roots = []
        for k in range(len(grid) - 1):
            if np.sign(s[k]) != np.sign(s[k + 1]):
                r = brentq(lambda b: slope(b, Pr, mode), grid[k], grid[k + 1], xtol=1e-7)
                roots.append(dict(B=r, Nu=W1.thermal(A6, r, Pr)['Nu'], slope_L16_at_root_plus=slope(r * 1.01, Pr, mode, L=16.0),
                                  slope_L12_at_root_plus=slope(r * 1.01, Pr, mode)))
        row['fixed_' + mode] = roots
    out.append(row)
    print(json.dumps(row), flush=True)
json.dump(out, open(DATA / "w1_reversal_thresholds.json", "w"), indent=1)
