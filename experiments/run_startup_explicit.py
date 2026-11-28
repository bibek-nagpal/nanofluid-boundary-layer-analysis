"""Checks of Theorem 5.9 (explicit start-up solution for F = xi) and of the certified values in Proposition 5.13.

  (1) Explicit kernel solution versus an independent Crank-Nicolson computation at xi = 1 (eps = 0.6).
  (2) First moment int_0^oo y H_sel = 1/(eps (2 - mu)).
  (3) Limit profile: exp((q1 - q) t) (H - H_sel)(xi) -> kappa xi exp(-eps xi^2/2), q1 = 2 eps.
  (4) Decay rate of sup_xi |H - H_sel| / xi against exp(-(q1 - q) t).
  (5) Closed form Nu_* = 6 pi / Gamma(1/4)^2 at mu = 5/2, eps = D = 1, and the reversal thresholds mu_*.
  (6) Truncation error for F = xi, S = 0: Nu_L - Nu_sel = D / I(L), I(L) = int_0^L exp(-eps t^2/2) / H_sel^2.
Writes results/data/startup_explicit.json.
"""
import _bootstrap  # noqa: F401
from repo_paths import DATA
import json, math
import numpy as np
import mpmath as mp
from scipy.integrate import quad
import startup_explicit as SE
from exact_source_solution import Phi, mu_star

OUT = {}
eps = 0.6

# (1) explicit solution versus Crank-Nicolson
rows = []
for mu in (0.4, 0.69, 1.5, 2.1):
    cn = SE.crank_nicolson_startup(eps, eps * mu, L=12.0, N=2400, dt=0.01, T=30.0, report=(2.0, 10.0, 30.0))
    for t in (2.0, 10.0, 30.0):
        ex = SE.H_explicit(t, 1.0, mu, eps)
        rows.append(dict(mu=mu, t=t, H_explicit=ex, H_crank_nicolson=cn[t], abs_diff=abs(ex - cn[t]),
                         rel_diff=abs(ex - cn[t]) / max(abs(ex), 1e-300)))
OUT["explicit_vs_cn"] = rows

# (2) first moment
OUT["first_moment"] = [dict(mu=mu, numerical=SE.first_moment(mu, eps), exact=1 / (eps * (2 - mu)))
                       for mu in (0.0, 0.4, 0.69, 1.5, 2.1, 2.5)]

# (3) limit profile
rows = []
for mu in (0.69, 1.5, 2.1):
    k = SE.kappa(mu, eps)
    for t in (5.0, 10.0, 15.0):
        for xi in (0.5, 1.0, 2.0):
            dev = SE.deviation(t, xi, mu, eps) * math.exp(2 * eps * t)   # = exp((q1-q)t)(H - H_sel)
            prof = k * xi * math.exp(-eps * xi * xi / 2)
            rows.append(dict(mu=mu, t=t, xi=xi, scaled_deviation=dev, profile=prof, rel_err=abs(dev / prof - 1)))
OUT["limit_profile"] = rows

# (4) rate: sup_xi |H - H_sel| / xi * exp((q1 - q) t) stays bounded (and tends to |kappa|)
rows = []
for mu in (0.69, 1.5):
    xs = np.linspace(0.05, 6.0, 120)
    for t in (2.0, 5.0, 10.0, 20.0):
        s = max(abs(SE.deviation(t, x, mu, eps)) / x for x in xs) * math.exp(2 * eps * t)
        rows.append(dict(mu=mu, t=t, scaled_sup=s, abs_kappa=abs(SE.kappa(mu, eps))))
OUT["rate"] = rows

# (5) certified values
mp.mp.dps = 30
nu52 = mp.sqrt(2) * Phi(2.5)                     # sqrt(2 A5 Pr D) Phi(mu) with eps = D = 1
OUT["Nu_star_mu_2p5"] = dict(formula=float(nu52), closed_form=float(6 * mp.pi / mp.gamma(0.25) ** 2),
                             certified_interval=[1.4338, 1.4342])
OUT["mu_star"] = [dict(ratio=r, mu_star=float(mu_star(r)), certified=c)
                  for r, c in ((1.0, [0.39665, 0.39675]), (0.7, [0.31975, 0.31985]), (0.5, [0.25455, 0.25465]))]

# (6) truncation error D / I(L) for F = xi, S = 0 (mu = 0.69, eps = 20/33, D = 1.65)
mu6, eps6, D6 = 0.69, 20 / 33, 1.65
rows = []
for L in (2.0, 4.0, 6.0, 8.0):
    I = quad(lambda s: math.exp(-eps6 * s * s / 2) / float(SE.H_sel(s, mu6, eps6)) ** 2, 0, L, limit=400)[0]
    rows.append(dict(L=L, I_L=I, Nu_L_minus_Nu_sel=D6 / I))
OUT["truncation_error_exact"] = dict(mu=mu6, eps=eps6, D=D6, rows=rows,
                                     Nu_sel=float(D6 * mp.sqrt(2 * eps6) * Phi(mu6)))

json.dump(OUT, open(DATA / "startup_explicit.json", "w"), indent=1, default=float)
print(json.dumps(OUT, indent=1, default=float))
