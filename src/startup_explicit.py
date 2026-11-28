"""Explicit solution of the cold start-up problem for the drift F = xi (Theorem 5.9 of the paper).

    H_t = H'' + eps*xi*H' + q*H,  H(t,0) = 1,  H(0+,.) = 0 (as an L^2_rho trace),  q = eps*mu.

With x = xi*exp(eps*t) and tau = (exp(2*eps*t) - 1)/(2*eps) the deviation exp(-q t)(H - H_sel) solves the
half-line heat equation with Dirichlet data and initial value -H_sel, so

    H(t,xi) = H_sel(xi) + exp(q t) * int_0^oo [K(tau,x-y) - K(tau,x+y)] (-H_sel(y)) dy,
    K(tau,z) = (4 pi tau)^(-1/2) exp(-z^2/(4 tau)).

H_sel is evaluated with parabolic-cylinder functions, H_sel(xi) = exp(-z^2/4) D_{mu-1}(z) / D_{mu-1}(0),
z = sqrt(eps)*xi, which is independent of the Hermite-function code in exact_source_solution.py.
"""
import math
import numpy as np
from scipy.integrate import quad
from scipy.special import pbdv


def H_sel(xi, mu, eps):
    z = math.sqrt(eps) * np.asarray(xi, float)
    return np.exp(-z * z / 4) * pbdv(mu - 1, z)[0] / pbdv(mu - 1, 0.0)[0]


def _hs(y, mu, eps):
    return float(H_sel(y, mu, eps))


def kernel_difference(tau, x, y):
    """K(tau, x-y) - K(tau, x+y), written stably as (4 pi tau)^(-1/2) exp(-(x-y)^2/(4tau)) (1 - exp(-x y/tau))."""
    return math.exp(-(x - y) ** 2 / (4 * tau)) * (-math.expm1(-x * y / tau)) / math.sqrt(4 * math.pi * tau)


def deviation(t, xi, mu, eps, ymax=None):
    """U(t, xi) such that H = H_sel + exp(q t) U."""
    tau = math.expm1(2 * eps * t) / (2 * eps)
    x = xi * math.exp(eps * t)
    if ymax is None:
        ymax = 12.0 / math.sqrt(eps) + 1.0
    pts = [p for p in (x - 8 * math.sqrt(tau), x, x + 8 * math.sqrt(tau)) if 0 < p < ymax]
    val, _ = quad(lambda y: kernel_difference(tau, x, y) * (-_hs(y, mu, eps)), 0.0, ymax,
                  points=pts or None, limit=400, epsabs=1e-15, epsrel=1e-12)
    return val


def H_explicit(t, xi, mu, eps):
    return _hs(xi, mu, eps) + math.exp(eps * mu * t) * deviation(t, xi, mu, eps)


def kappa(mu, eps):
    """Coefficient of the limit profile: exp((q1-q)t)(H - H_sel) -> kappa * xi * exp(-eps xi^2/2), q1 = 2 eps."""
    return -(4 * math.pi) ** -0.5 * (2 * eps) ** 1.5 / (eps * (2 - mu))


def first_moment(mu, eps):
    """Numerical int_0^oo y H_sel(y) dy; the exact value is 1/(eps (2 - mu))."""
    return quad(lambda y: y * _hs(y, mu, eps), 0, 12.0 / math.sqrt(eps) + 1.0, limit=400, epsabs=1e-14, epsrel=1e-12)[0]


def crank_nicolson_startup(eps, q, L=12.0, N=2400, dt=0.01, T=30.0, report=(2.0, 10.0, 30.0), x_probe=1.0):
    """Independent finite-difference solution (Crank-Nicolson with a Rannacher backward-Euler start), F = xi."""
    from scipy.sparse import diags, identity
    from scipy.sparse.linalg import splu
    x = np.linspace(0, L, N + 1); h = x[1] - x[0]; xi = x[1:-1]; b = eps * xi
    lo = 1 / h ** 2 - b / (2 * h); up = 1 / h ** 2 + b / (2 * h)
    A = diags([lo[1:], np.full(N - 1, -2 / h ** 2 + q), up[:-1]], [-1, 0, 1], format="csc")
    g = np.zeros(N - 1); g[0] = lo[0]
    I = identity(N - 1, format="csc"); lu = splu((I - 0.5 * dt * A).tocsc()); Bm = I + 0.5 * dt * A
    lu_be = splu((I - 0.25 * dt * A).tocsc())
    H = np.zeros(N - 1); out = {}; steps = int(round(T / dt)); rep = {int(round(r / dt)): r for r in report}
    for n in range(1, steps + 1):
        if n <= 2:
            for _ in range(4):
                H = lu_be.solve(H + 0.25 * dt * g)
        else:
            H = lu.solve(Bm @ H + dt * g)
        if n in rep:
            out[rep[n]] = float(np.interp(x_probe, xi, H))
    return out
