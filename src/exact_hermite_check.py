"""Closed form for lambda = 1 (F = xi + S exactly, any M, A_i), Gr=Br=A=0, selected (fast-decaying) solution:
   x = xi + S,  y = sqrt(eps/2) x,  nu = mu - 1,  H_f = exp(-eps x^2/2) He_nu-type Hermite function H_nu(y)
   Nu = D [ eps S - sqrt(2 eps) nu H_{nu-1}(y_S)/H_nu(y_S) ],   y_S = sqrt(eps/2) S.
Checked against (i) the S=0 Gamma-function formula, (ii) selected BVP solutions (Robin far-field condition)."""
from repo_paths import DATA, FIGURES, VERIFY  # noqa: F401
import json, numpy as np, mpmath as mp
from scipy.integrate import solve_bvp
mp.mp.dps = 30


def nu_hermite(mu, eps, D, S):
    nu = mu - 1; y = mp.sqrt(eps / 2) * S
    return D * (eps * S - mp.sqrt(2 * eps) * nu * mp.hermite(nu - 1, y) / mp.hermite(nu, y))


def nu_gamma(mu, eps, D):
    return D * mp.sqrt(2 * eps) * mp.gamma(1 - mu / 2) / mp.gamma((1 - mu) / 2)


def nu_bvp(mu, eps, D, S, L=14.0):
    q = mu * eps
    def ode(t, y): return np.vstack([y[1], -eps * (t + S) * y[1] - q * y[0]])
    xL = L + S
    def bc(ya, yb): return np.array([ya[0] - 1, yb[1] - (-eps * xL + (mu - 1) / xL) * yb[0]])
    t = np.linspace(0, L, 500); s = solve_bvp(ode, bc, t, np.vstack([np.exp(-t), -np.exp(-t)]), tol=1e-11, max_nodes=100000)
    return float(-D * s.sol(0)[1]), int(s.status)
