"""Shared tools for the thermal analysis.

Energy equation of Sandeep et al. (2026) with the flow F(xi) held fixed (Gr = 0):
    D (H'' + H'/R) + D*q*H + A5*Pr*(kappa/R)*F*H' + S_add(xi) = 0,
    D = A6 + Ra,  q = A1*A6*B/(A2*D),  S_add = A3*Br*M*F'^2 + (A1*A6/A2)*A*F'.
Flat limit (kappa -> inf): D H'' + D q H + A5 Pr F H' + S_add = 0.

Far-field closures (no fixed truncation value):
  * curved sheet, F -> F_inf, q = 0:      H ~ R^(-c),  c = eps*kappa*F_inf,   Robin: H' = -(c/R) H
  * flat stagnation, F ~ xi + c0, q >= 0: fast mode H ~ xi^(mu-1) exp(-eps(xi^2/2 + c0 xi)),
                                           Robin: H' = (-eps (xi + c0) + (mu-1)/xi) H
"""
from repo_paths import DATA, FIGURES, VERIFY  # noqa: F401
import math
import numpy as np
from scipy.integrate import solve_bvp, solve_ivp


class FlowExt:
    """Flow solution on [0, Lf] with an analytic extension beyond Lf."""

    def __init__(self, sol, Lf, kind):
        self.sol, self.Lf, self.kind = sol, Lf, kind
        y = sol.sol(Lf)
        self.F_L, self.Fp_L = float(y[0]), float(y[1])
        self.c0 = self.F_L - Lf                    # flat stagnation: F ~ xi + c0
        self.Finf = self.F_L                       # curved stretching: F -> F_inf (Fp ~ 0)

    def F(self, x):
        x = np.asarray(x, float); out = np.empty_like(x)
        inside = x <= self.Lf
        out[inside] = self.sol.sol(x[inside])[0]
        if self.kind == "stagnation":
            out[~inside] = x[~inside] + self.c0
        else:
            out[~inside] = self.Finf
        return out

    def Fp(self, x):
        x = np.asarray(x, float); out = np.empty_like(x)
        inside = x <= self.Lf
        out[inside] = self.sol.sol(x[inside])[1]
        out[~inside] = 1.0 if self.kind == "stagnation" else 0.0
        return out


def thermal_bvp(flow, pr, A6, Pr, Ra=0.0, B=0.0, Br=0.0, A=0.0, M=0.0, kappa=None, L=None,
                far="robin", tol=1e-10):
    """Solve the linear thermal BVP on [0, L] with a far-field closure.
    far = 'robin' (asymptotic decaying mode) or 'dirichlet' (H(L) = 0)."""
    D = A6 + Ra; eps = pr['A5'] * Pr / D; q = pr['A1'] * A6 * B / (pr['A2'] * D); mu = q / eps

    def coef(x):
        F = flow.F(x); Fp = flow.Fp(x)
        Sadd = (pr['A3'] * Br * M * Fp**2 + pr['A1'] * A6 / pr['A2'] * A * Fp) / D
        if kappa is None:
            return eps * F, Sadd
        R = x + kappa
        return 1.0 / R + eps * kappa * F / R, Sadd

    def ode(x, y):
        b, s = coef(x)
        return np.vstack([y[1], -b * y[1] - q * y[0] - s])

    def bc(ya, yb):
        if far == "dirichlet":
            return np.array([ya[0] - 1.0, yb[0]])
        if kappa is None:   # flat stagnation fast mode
            g = -eps * (L + flow.c0) + (mu - 1.0) / L
        else:               # curved, q = 0 required
            g = -eps * kappa * flow.Finf / (L + kappa)
        return np.array([ya[0] - 1.0, yb[1] - g * yb[0]])

    x = np.linspace(0, L, 1500)
    y0 = np.vstack([np.exp(-x), -np.exp(-x)])
    s = solve_bvp(ode, bc, x, y0, tol=tol, max_nodes=400000)
    return dict(Nu=float(-D * s.sol(0)[1]), success=bool(s.success), status=int(s.status),
                max_rms_residual=float(np.max(s.rms_residuals)), nodes=int(s.x.size), mu=mu, q=q, eps=eps), s


def sourcefree_quadrature(flow, pr, A6, Pr, Ra=0.0, kappa=None, rtol=1e-11):
    """Source-free Nu from the exact quadrature Nu = D/(kappa I) (curved) or D/I (flat),
    with the analytic tail beyond the flow domain."""
    D = A6 + Ra; eps = pr['A5'] * Pr / D
    Lf = flow.Lf
    if kappa is None:
        def rhs(t, y):
            return [eps * flow.F(np.array([t]))[0], math.exp(-y[0])]
        v = solve_ivp(rhs, [0, Lf], [0.0, 0.0], rtol=rtol, atol=1e-14, method="DOP853").y[:, -1]
        uL, I = v
        # tail: u = uL + eps*(c0 (x-L) + (x^2-L^2)/2); integral of exp(-u) from L to inf (erfc form)
        from scipy.special import erfcx
        a = eps / 2.0; bco = eps * (flow.c0 + Lf)       # u - uL = a*t^2 + bco*t, t = x - L
        z = bco / (2 * math.sqrt(a))
        tail = math.exp(-uL) * math.sqrt(math.pi / (4 * a)) * erfcx(z)
        return D / (I + tail)
    smax = math.log1p(Lf / kappa)
    def rhs(s, y):
        x = kappa * math.expm1(s)
        return [eps * kappa * flow.F(np.array([x]))[0], math.exp(-y[0])]
    v = solve_ivp(rhs, [0, smax], [0.0, 0.0], rtol=rtol, atol=1e-14, method="DOP853").y[:, -1]
    uL, I = v
    tail = math.exp(-uL) / (eps * kappa * flow.Finf)
    return D / (kappa * (I + tail))
