"""W1 (flat stagnation-point flow, lambda=3, S=0.5, M=1, Gr=Br=A=0) with a temperature-proportional source B>0.
The semi-infinite problem is NOT determined by H(inf)=0 (two decaying modes). We solve the *selected* problem:
H must not contain the slow (advective) mode, i.e. H = o(xi^{-mu}). Implemented with the fast-mode Robin condition
    H'(L) = (-eps F(L) + (mu-1)/F(L)) H(L),   mu = q/eps,
and checked against H(L)=0 and against a larger L.  Also computes the critical source B_c(Pr) at which the selected
problem loses its positive solution (fast solution with H(0)=0, principal eigenvalue)."""
from repo_paths import DATA, FIGURES, VERIFY  # noqa: F401
import json, numpy as np
from scipy.integrate import solve_bvp, solve_ivp
from scipy.optimize import brentq
from curved_bvp import property_ratios

PHI = 0.03; pr = property_ratios(PHI); A6_0 = 1.15; RA = 0.5
FLOW = dict(lam=3.0, S=0.5, M=1.0)


def flat_flow(L=14.0):
    A1, A2, A3 = pr['A1'], pr['A2'], pr['A3']; M = FLOW['M']
    def ode(t, y):
        F, v, w = y
        return np.vstack([v, w, (-A1 * (F * w - v * v + 1) + A3 * M * (v - 1)) / A2])
    def bc(ya, yb): return np.array([ya[0] - FLOW['S'], ya[1] - FLOW['lam'], yb[1] - 1])
    t = np.linspace(0, L, 500); e = np.exp(-t); d = FLOW['lam'] - 1
    s = solve_bvp(ode, bc, t, np.vstack([FLOW['S'] + t + d * (1 - e), 1 + d * e, -d * e]), tol=1e-11, max_nodes=200000)
    assert s.status == 0
    return s


FL = flat_flow(14.0)


def F_of(x):
    """flow on [0,14] from the BVP; beyond, F = xi + delta (F'=1 to exponential accuracy)."""
    x = np.asarray(x, float)
    delta = FL.sol(14.0)[0] - 14.0
    return np.where(x <= 14.0, FL.sol(np.minimum(x, 14.0))[0], x + delta)


def thermal(A6, B, Pr, L=12.0, bc_type="robin", Ra=RA):
    D = A6 + Ra; eps = pr['A5'] * Pr / D; q = pr['A1'] * A6 * B / (pr['A2'] * D); mu = q / eps
    def ode(t, y): return np.vstack([y[1], -eps * F_of(t) * y[1] - q * y[0]])
    FL_ = float(F_of(L))
    def bc(ya, yb):
        if bc_type == "dirichlet": return np.array([ya[0] - 1, yb[0]])
        return np.array([ya[0] - 1, yb[1] - (-eps * FL_ + (mu - 1) / FL_) * yb[0]])
    t = np.linspace(0, L, 400)
    s = solve_bvp(ode, bc, t, np.vstack([np.exp(-t), -np.exp(-t)]), tol=1e-10, max_nodes=200000)
    xs = np.linspace(0, L, 2000)
    return dict(Nu=float(-D * s.sol(0)[1]), status=int(s.status), minH=float(s.sol(xs)[0].min()),
                res=float(np.max(s.rms_residuals)), mu=mu)


def critical_B(Pr, A6=A6_0, Ra=RA, L=12.0):
    """Smallest B>0 for which the fast-decaying solution vanishes at the wall (principal eigenvalue)."""
    D = A6 + Ra; eps = pr['A5'] * Pr / D
    def H0(B):
        q = pr['A1'] * A6 * B / (pr['A2'] * D); mu = q / eps; FL_ = float(F_of(L))
        y0 = [1.0, (-eps * FL_ + (mu - 1) / FL_)]
        s = solve_ivp(lambda t, y: [y[1], -eps * float(F_of(t)) * y[1] - q * y[0]], [L, 0.0], y0, rtol=1e-11, atol=1e-14, method="DOP853")
        return s.y[0, -1]
    lo = 0.01
    f_lo = H0(lo)
    while lo < 500.0:                      # march upward (5% steps) to the first sign change of H_f(0)
        hi = 1.05 * lo + 0.02; f_hi = H0(hi)
        if np.sign(f_lo) != np.sign(f_hi):
            return float(brentq(H0, lo, hi, xtol=1e-10))
        lo, f_lo = hi, f_hi
    return float("nan")
