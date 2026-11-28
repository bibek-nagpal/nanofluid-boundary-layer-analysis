"""Which heating parameter is held fixed when the conductivity changes?

Sandeep et al.'s source is q''' ~ k_nf B (T - T_inf), so the dimensionless coefficient of H in the energy
equation, C = A1*A6*B/A2, contains A6. Two comparisons:
   fixed B  (the heating coefficient scales with k_nf; Sandeep et al.'s parameterization)
   fixed C  (fixed dimensional volumetric heating coefficient; B = C*A2/(A1*A6))
(a) exact case F = xi (S = 0): at fixed C, mu = C/(A5 Pr) is independent of A6 and
    dlnNu/dlnA6 = A6/(2D) > 0 on the positive-flux branch 0 <= mu < 1.
(b) exact case F = xi + S (S = 0.5), via the Hermite formula, at fixed C.
(c) W1 (lambda = 3, S = 0.5, M = 1, phi = 0.03) selected problem: sign of dNu/dA6 at fixed C on the
    same (B0, Pr) grid as the fixed-B map, where B0 is the value of B at the baseline A6 = 1.15.
Writes results/data/fixed_source_comparison.json
"""
import _bootstrap  # noqa: F401  (adds src/ to sys.path)
from repo_paths import DATA, FIGURES, VERIFY  # noqa: F401
import json, numpy as np, mpmath as mp
from exact_hermite_check import nu_hermite
import w1_selected as W1

mp.mp.dps = 30
out = {}
A6_0, Ra = 1.15, 0.5


def nu_exact_S0(mu, A5Pr, D):
    return mp.sqrt(2 * A5Pr * D) * mp.gamma(1 - mu / 2) * mp.rgamma((1 - mu) / 2)


# (a) table: fixed B vs fixed C, A1 = A2 = A5 Pr = 1, baseline B = 0.6
rows = []
for A6 in (1.05, 1.15, 1.30):
    D = A6 + Ra
    rows.append(dict(A6=A6, Nu_fixed_B=float(nu_exact_S0(mp.mpf(A6) * 0.6, 1, D)),
                     Nu_fixed_C=float(nu_exact_S0(mp.mpf(1.15) * 0.6, 1, D))))
out['exact_S0_table'] = rows
# elasticity at fixed C over the positive branch, by finite differences of the exact formula
el = []
for mu in (0.1, 0.345, 0.69, 0.95):
    h = mp.mpf('1e-8'); f = lambda a6: mp.log(nu_exact_S0(mp.mpf(mu), 1, a6 + Ra))
    e = (f(A6_0 * (1 + h)) - f(A6_0 * (1 - h))) / (mp.log(1 + h) - mp.log(1 - h))
    el.append(dict(mu=mu, elasticity_fixed_C=float(e), A6_over_2D=A6_0 / (2 * (A6_0 + Ra))))
out['exact_S0_fixed_C_elasticity'] = el

# (b) S = 0.5, fixed C and fixed B, A5Pr = 1
rows = []
for mu0 in (0.2, 0.4, 0.6, 0.8, 0.95):
    def nu(a6, fixed):
        D = a6 + Ra; eps = mp.mpf(1) / D
        mu = mp.mpf(mu0) if fixed == "C" else mp.mpf(mu0) * a6 / A6_0
        return nu_hermite(mu, eps, D, mp.mpf(0.5))
    h = mp.mpf('1e-7')
    r = dict(mu0=mu0)
    for fx in ("B", "C"):
        r['dNu_dA6_fixed_' + fx] = float((nu(A6_0 * (1 + h), fx) - nu(A6_0 * (1 - h), fx)) / (2 * A6_0 * h))
    r['Nu'] = float(nu(mp.mpf(A6_0), "C"))
    rows.append(r)
out['exact_S05'] = rows

# (c) W1 map at fixed C
Bs = np.linspace(0, 1.0, 26); Prs = np.array([1, 1.5, 2, 3, 4, 5, 6.2, 7, 8, 10.0]); dA = 0.02
S = np.zeros((len(Prs), len(Bs))); S16 = np.full_like(S, np.nan); ok = np.ones_like(S, bool)
for i, p in enumerate(Prs):
    for j, b0 in enumerate(Bs):
        a_up, a_dn = A6_0 * (1 + dA), A6_0 * (1 - dA)
        up = W1.thermal(a_up, b0 * A6_0 / a_up, p); dn = W1.thermal(a_dn, b0 * A6_0 / a_dn, p)
        S[i, j] = (up['Nu'] - dn['Nu']) / (2 * A6_0 * dA); ok[i, j] = up['status'] == 0 and dn['status'] == 0
        if j % 5 == 0:
            up2 = W1.thermal(a_up, b0 * A6_0 / a_up, p, L=16.0); dn2 = W1.thermal(a_dn, b0 * A6_0 / a_dn, p, L=16.0)
            S16[i, j] = (up2['Nu'] - dn2['Nu']) / (2 * A6_0 * dA)
out['W1_fixed_C'] = dict(B0=Bs.tolist(), Pr=Prs.tolist(), slope=S.tolist(), all_status_ok=bool(ok.all()),
                         min_slope=float(S.min()), n_negative=int((S < 0).sum()),
                         max_rel_diff_L12_L16=float(np.nanmax(np.abs(S - S16) / np.maximum(1, np.abs(S16)))))
json.dump(out, open(DATA / "fixed_source_comparison.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != 'W1_fixed_C'}, indent=1))
print("W1 fixed C: n_negative", out['W1_fixed_C']['n_negative'], "min slope", out['W1_fixed_C']['min_slope'],
      "status ok", out['W1_fixed_C']['all_status_ok'], "L12 vs L16", out['W1_fixed_C']['max_rel_diff_L12_L16'])
