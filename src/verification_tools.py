"""Helper computations used by tests/verify_claims.py (each recomputes from scratch)."""
from repo_paths import DATA, FIGURES, VERIFY  # noqa: F401
import math, numpy as np, mpmath as mp
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import pbdv
from scipy.sparse import diags, identity
from scipy.sparse.linalg import splu, spsolve
from scipy.linalg import eigh_tridiagonal
from curved_bvp import property_ratios
from sourcefree_quadrature import w1_flow, w2_flow
from thermal_tools import FlowExt, thermal_bvp
from exact_hermite_check import nu_hermite
import w1_selected as W1

mp.mp.dps = 30
PHI = 0.03; PR = property_ratios(PHI); A6_0, RA = 1.15, 0.5
_F1, _L1 = w1_flow(PHI)


def H_fast_exact(xi, mu, eps):
    z = math.sqrt(eps) * np.asarray(xi, float)
    return np.exp(-z * z / 4) * pbdv(mu - 1, z)[0] / pbdv(mu - 1, 0.0)[0]


def min_fast_exact(mu, eps):
    return float(H_fast_exact(np.linspace(0, 12, 6001), mu, eps).min())


def w2_truncated_elasticity(L, A6=1.8, Ra=2.0, Pr=0.7, h=1e-4):
    f2, L2 = w2_flow(PHI); fl = FlowExt(f2, L2, "stretching")
    nu = lambda a: thermal_bvp(fl, PR, a, Pr, Ra=Ra, kappa=5.0, L=L, far="dirichlet")[0]['Nu']
    return (math.log(nu(A6 * (1 + h))) - math.log(nu(A6 * (1 - h)))) / (math.log1p(h) - math.log1p(-h))


def nu_outer_amplitude(C, L, mu, eps, D):
    E = mp.hyp1f1(mu / 2, 0.5, -eps * L * L / 2); O = L * mp.hyp1f1((mu + 1) / 2, 1.5, -eps * L * L / 2)
    return float(-D * (C * mp.mpf(L) ** (-mu) - E) / O)


def nu_outer_amplitude_limit(C, mu, eps, D):
    AE = mp.gamma(0.5) / mp.gamma((1 - mp.mpf(mu)) / 2) * (eps / 2) ** (-mu / 2)
    AO = mp.gamma(1.5) / mp.gamma(1 - mp.mpf(mu) / 2) * (eps / 2) ** (-(mu + 1) / 2)
    return float(-D * (C - AE) / AO)


def w2_flow_hypotheses(f2):
    xs = np.linspace(0, 120, 24001); Y = f2.sol(xs); sel = (xs > 5) & (xs < 25)
    return dict(min_Fp=float(Y[1].min()), max_Fpp=float(Y[2][xs < 60].max()),
                rate=float(-np.polyfit(xs[sel], np.log(np.abs(Y[1][sel])), 1)[0]))


def shifted_fast_mode_W1(Pr=1.0, B=0.6):
    D = A6_0 + RA; eps = PR['A5'] * Pr / D; q = PR['A1'] * A6_0 * B / (PR['A2'] * D); mu = q / eps
    delta = float(_F1.sol(_L1)[0] - _L1); F = lambda x: float(_F1.sol(x)[0]) if x <= _L1 else x + delta
    L0 = 13.0; s = solve_ivp(lambda x, y: [-y[0] ** 2 - eps * F(x) * y[0] - q], [L0, 0.0], [-eps * F(L0) + (mu - 1) / F(L0)],
                             rtol=1e-11, atol=1e-13, dense_output=True, method="DOP853")
    xs = np.linspace(0, L0, 2601); yv = s.sol(xs)[0]
    lnH = np.concatenate([[0], np.cumsum(0.5 * (yv[1:] + yv[:-1]) * np.diff(xs))])
    def lr(x, shift):
        i = int(round(x / (xs[1] - xs[0]))); z = x + (delta if shift else 0)
        return lnH[i] - ((mu - 1) * math.log(z) - eps * z * z / 2)
    return dict(var_corr=abs(lr(12, True) - lr(8, True)), var_unsh=abs(lr(12, False) - lr(8, False)))


def q1_exact(eps, h=0.005, L=14.0):
    x = np.arange(h, L, h)
    return float(eigh_tridiagonal(2 / h ** 2 + eps / 2 + eps ** 2 * x ** 2 / 4, -np.ones(len(x) - 1) / h ** 2, select='i', select_range=(0, 0))[0][0])


def B_c_W1(Pr, h=0.005, L=12.0):
    eps = PR['A5'] * Pr / (A6_0 + RA); x = np.arange(h, L, h); ff = _F1.sol(x)[0]; fp = _F1.sol(x)[1]
    lam = eigh_tridiagonal(2 / h ** 2 + eps * fp / 2 + eps ** 2 * ff ** 2 / 4, -np.ones(len(x) - 1) / h ** 2, select='i', select_range=(0, 0))[0][0]
    return float(lam * (A6_0 + RA) * PR['A2'] / (PR['A1'] * A6_0))


def _startup(Ffun, eps, q, L=12.0, N=2400, dt=0.01, T=60.0):
    x = np.linspace(0, L, N + 1); h = x[1] - x[0]; xi = x[1:-1]; b = eps * Ffun(xi)
    lo = 1 / h ** 2 - b / (2 * h); up = 1 / h ** 2 + b / (2 * h)
    A = diags([lo[1:], np.full(N - 1, -2 / h ** 2 + q), up[:-1]], [-1, 0, 1], format="csc")
    g = np.zeros(N - 1); g[0] = lo[0]; I = identity(N - 1, format="csc")
    lu = splu((I - 0.5 * dt * A).tocsc()); lu_be = splu((I - 0.25 * dt * A).tocsc()); Bm = I + 0.5 * dt * A
    H = np.zeros(N - 1)
    for n in range(1, int(round(T / dt)) + 1):
        if n <= 2:
            for _ in range(4): H = lu_be.solve(H + 0.25 * dt * g)
        else:
            H = lu.solve(Bm @ H + dt * g)
    return xi, H, h


def startup_exact(mu, eps, T=60.0):
    xi, H, h = _startup(lambda s: s, eps, mu * eps, T=T); return float(np.interp(1.0, xi, H))


def startup_W1_nu(B, Pr, T=40.0):
    D = A6_0 + RA; eps = PR['A5'] * Pr / D; q = PR['A1'] * A6_0 * B / (PR['A2'] * D)
    delta = float(_F1.sol(_L1)[0] - _L1)
    F = np.vectorize(lambda x: float(_F1.sol(x)[0]) if x <= _L1 else x + delta)
    xi, H, h = _startup(F, eps, q, T=T); return float(-D * (-3 + 4 * H[0] - H[1]) / (2 * h))


def w2_growth_rates():
    import w2_unsteady as U
    out = {}
    for B in (0.2, 0.6):
        hst = U.run(B)["history"]; out[B] = math.log(abs(hst[-1]["H_at_100"]) / abs(hst[-3]["H_at_100"])) / 20.0
    return out


def corollary2_check(mu0, S, P, A6=A6_0, Ra=RA):
    mu0, S, P = mp.mpf(mu0), mp.mpf(S), mp.mpf(P)
    nu = lambda a6: nu_hermite(mu0, P / (a6 + Ra), a6 + Ra, S)
    h = mp.mpf('1e-12'); fd = (nu(A6 * (1 + h)) - nu(A6 * (1 - h))) / (2 * A6 * h)
    D = mp.mpf(A6) + Ra; x = S * mp.sqrt(P / (2 * D))
    R = lambda z: mp.hermite(mu0 - 2, z) / mp.hermite(mu0 - 1, z)
    Q = R(x) - x * mp.diff(R, x)
    return float(fd), float((1 - mu0) * mp.sqrt(P / (2 * D)) * Q)


def reversal_W1(Pr, mode, lo=None, hi=None):
    def slope(B, h=1e-4):
        a, b = A6_0 * (1 + h), A6_0 * (1 - h)
        Ba, Bb = (B, B) if mode == "B" else (B * A6_0 / a, B * A6_0 / b)
        return (W1.thermal(a, Ba, Pr)['Nu'] - W1.thermal(b, Bb, Pr)['Nu']) / (2 * A6_0 * h)
    lo, hi = (0.2, 0.6) if mode == "B" else (0.7, 1.3)
    return brentq(slope, lo, hi, xtol=1e-7)


def Q_corollary2(x, nu):
    x, nu = mp.mpf(x), mp.mpf(nu)
    R = lambda z: mp.hermite(nu - 1, z) / mp.hermite(nu, z)
    return float(R(x) - x * mp.diff(R, x))
