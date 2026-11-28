"""Source-free heat transfer (Br = A = B = 0) by exact quadrature, including the far-field tail analytically.
Flat (W1):    Nu = D / I,        I = int_0^inf exp(-u) dxi,  u = eps * int_0^xi F
Curved (W2):  Nu = D / (k I),    I = int_0^inf exp(-u) ds,   s = ln(R/k), du/ds = eps k F
Elasticity (exact, Proposition 3.1):  dlnNu/dlnA6 = (A6/D) (1 - <u>),  <u> = int u e^{-u} / I.
No finite differences and no thermal BVP are used here.
"""
from repo_paths import DATA, FIGURES, VERIFY  # noqa: F401
import json, numpy as np
from scipy.integrate import solve_bvp, quad
from scipy.special import erfcx
from curved_bvp import property_ratios, Params, solve_collocation


def w1_flow(phi, lam=3.0, S=0.5, M=1.0, L=14.0):
    pr = property_ratios(phi); A1, A2, A3 = pr['A1'], pr['A2'], pr['A3']
    def ode(t, y):
        F, v, w = y
        return np.vstack([v, w, (-A1 * (F * w - v * v + 1) + A3 * M * (v - 1)) / A2])
    def bc(ya, yb): return np.array([ya[0] - S, ya[1] - lam, yb[1] - 1])
    t = np.linspace(0, L, 500); e = np.exp(-t); d = lam - 1
    s = solve_bvp(ode, bc, t, np.vstack([S + t + d * (1 - e), 1 + d * e, -d * e]), tol=1e-11, max_nodes=200000)
    assert s.status == 0
    return s, L


def w2_flow(phi, kappa=5.0, lam=1.0, S=0.5, M=1.0, L=120.0):
    pr = property_ratios(phi)
    p = Params(**{k: pr[k] for k in ('A1', 'A2', 'A3', 'A4', 'A5')}, A6=1.0, kappa=kappa, lam=lam, S=S, Finf=0.0, c_ue=0.0,
               M=M, Gr=0.0, energy=False)
    o, s = solve_collocation(p, L=L, tol=1e-10, n0=800)
    assert o['status'] == 0
    return s, L


def quad_w1(flow, L, eps, n=160001):
    """returns I, <u>  (flat). Beyond L: F = xi + delta."""
    sol = flow; delta = sol.sol(L)[0] - L
    xs = np.linspace(0, L, n); F = sol.sol(xs)[0]
    G = np.concatenate([[0], np.cumsum(0.5 * (F[1:] + F[:-1]) * np.diff(xs))]); u = eps * G
    w = np.exp(-u)
    I0 = np.trapezoid(w, xs); J0 = np.trapezoid(u * w, xs)
    uL = u[-1]; a = np.sqrt(eps / 2) * (L + delta)
    tailI = np.exp(-uL) * np.sqrt(np.pi / (2 * eps)) * erfcx(a)
    # tail of int u e^{-u}: u = uL + eps/2[(x+d)^2-(L+d)^2]; int_L^inf (eps/2)[(x+d)^2-(L+d)^2] e^{-...}
    f = lambda x: (uL + eps / 2 * ((x + delta)**2 - (L + delta)**2)) * np.exp(-(uL + eps / 2 * ((x + delta)**2 - (L + delta)**2)))
    tailJ = quad(f, L, np.inf, epsabs=1e-16, limit=200)[0]
    I = I0 + tailI; J = J0 + tailJ
    return I, J / I


def quad_w2(flow, L, eps, kappa, n=480001):
    sol = flow; Finf = float(sol.sol(L)[0])
    xs = np.linspace(0, L, n); F = sol.sol(xs)[0]; R = xs + kappa
    # u as function of xi: du/dxi = eps*kappa*F/R ; ds = dxi/R
    dudx = eps * kappa * F / R
    u = np.concatenate([[0], np.cumsum(0.5 * (dudx[1:] + dudx[:-1]) * np.diff(xs))])
    w = np.exp(-u) / R
    I0 = np.trapezoid(w, xs); J0 = np.trapezoid(u * w, xs)
    uL = u[-1]; c = eps * kappa * Finf
    # exact tails with F = Finf beyond L (u = uL + c t, t = s - s_L):
    #   int_0^inf e^{-uL - c t} dt = e^{-uL}/c ;  int_0^inf (uL + c t) e^{-uL - c t} dt = e^{-uL} (uL/c + 1/c)
    I = I0 + np.exp(-uL) / c
    J = J0 + np.exp(-uL) * (uL + 1) / c
    return I, J / I


def nu_and_elasticity(cfg, flow, L, A6, Ra, Pr, phi, kappa=5.0, n=None):
    pr = property_ratios(phi); D = A6 + Ra; eps = pr['A5'] * Pr / D
    if cfg == "W1":
        I, ub = quad_w1(flow, L, eps, **({} if n is None else dict(n=n))); Nu = D / I
    else:
        I, ub = quad_w2(flow, L, eps, kappa, **({} if n is None else dict(n=n))); Nu = D / (kappa * I)
    return Nu, (A6 / D) * (1 - ub), ub
