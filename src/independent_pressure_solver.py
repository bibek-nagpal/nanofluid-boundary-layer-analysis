"""Independent formulation: keep the pressure P as a state variable and solve the PARENT equations (11)-(12)
of Sandeep et al. (2026) directly (no pressure elimination, no shared right-hand-side routine with curved_bvp.py):
    F' = v, v' = w,
    A2 w' = 2 kappa P/R + A1 (kappa/R)(v^2 - F w - F v/R) + A3 M (v - c) - A2 (w/R - v/R^2)     [Eq. 12 solved for F''']
    P' = A1 v^2 / R                                                                            [Eq. 11]
with F(0)=S, F'(0)=lam, F'(L)=Finf, F''(L)=0. Used for (i) the curved-sheet benchmark, (ii) the W2 flow,
(iii) Chebyshev cross-check acceptance records (residuals and resolution) for the eliminated formulation.
"""
from repo_paths import DATA, FIGURES, VERIFY  # noqa: F401
import json, numpy as np
from scipy.integrate import solve_bvp
from curved_bvp import Params, solve_collocation, solve_chebyshev, property_ratios


def parent_solve(kappa, lam=1.0, S=0.0, M=0.0, c=0.0, Finf=0.0, A=(1, 1, 1), L=60.0, tol=1e-10):
    A1, A2, A3 = A
    def ode(t, y):
        F, v, w, P = y; R = t + kappa
        wp = (2 * kappa * P / R + A1 * (kappa / R) * (v * v - F * w - F * v / R) + A3 * M * (v - c)) / A2 - (w / R - v / R**2)
        return np.vstack([v, w, wp, A1 * v * v / R])
    def bc(ya, yb): return np.array([ya[0] - S, ya[1] - lam, yb[1] - Finf, yb[2]])
    t = np.linspace(0, L, 1000); e = np.exp(-t)
    y0 = np.vstack([S + Finf * t + (lam - Finf) * (1 - e), Finf + (lam - Finf) * e, -(lam - Finf) * e, -0.1 * e])
    s = solve_bvp(ode, bc, t, y0, tol=tol, max_nodes=400000)
    return s
