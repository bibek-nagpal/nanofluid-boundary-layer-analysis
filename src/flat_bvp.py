"""Well-posed reference configuration W1: flat stagnation-point flow towards a stretching sheet
(the kappa -> infinity limit of Sandeep et al.'s model, Eqs. 12-13 with pressure eliminated):

  A2 F''' + A1 (F F'' - F'^2 + 1) - A3 M (F' - 1) + A4 Gr H = 0
  (A6 + Ra) H'' + A3 Br M F'^2 + (A1 A6/A2)(A F' + B H) + A5 Pr F H' = 0
  F(0)=S, F'(0)=lam, H(0)=1;  F'(inf)=1, H(inf)=0
  Cf = A2 F''(0) (wall shear with mu_nf),  Nu = -(A6 + Ra) H'(0)

Two independent solvers: solve_bvp (collocation) and Chebyshev collocation + Newton.
"""
from repo_paths import DATA, FIGURES, VERIFY  # noqa: F401
import numpy as np
from scipy.integrate import solve_bvp
from scipy.optimize import root
from curved_bvp import cheb


def _f3(F, F1, F2, H, p):
    return -(p['A1'] * (F * F2 - F1**2 + 1) - p['A3'] * p['M'] * (F1 - 1) + p['A4'] * p['Gr'] * H) / p['A2']


def _h2(F, F1, H, H1, p):
    return -(p['A3'] * p['Br'] * p['M'] * F1**2 + p['A1'] * p['A6'] / p['A2'] * (p['A'] * F1 + p['B'] * H)
             + p['A5'] * p['Pr'] * F * H1) / (p['A6'] + p['Ra'])


DEFAULT = dict(A1=1., A2=1., A3=1., A4=1., A5=1., A6=1., M=0., Gr=0., Ra=0., Br=0., A=0., B=0., Pr=1., lam=0., S=0.)


def solve_flat(p, L=15.0, tol=1e-9, guess=None):
    p = dict(DEFAULT, **p)

    def ode(x, y):
        F, F1, F2, H, H1 = y
        return np.vstack([F1, F2, _f3(F, F1, F2, H, p), H1, _h2(F, F1, H, H1, p)])

    def bc(ya, yb):
        return np.array([ya[0] - p['S'], ya[1] - p['lam'], ya[3] - 1, yb[1] - 1, yb[3]])

    if guess is None:
        x = np.linspace(0, L, 300); e = np.exp(-x); d = p['lam'] - 1
        y = np.vstack([p['S'] + x + d * (1 - e), 1 + d * e, -d * e, e, -e])
    else:
        x, y = guess
    s = solve_bvp(ode, bc, x, y, tol=tol, max_nodes=200000)
    y0 = s.sol(0.0)
    return dict(status=s.status, F2_0=y0[2], H1_0=y0[4], Cf=p['A2'] * y0[2], Nu=-(p['A6'] + p['Ra']) * y0[4]), s


def solve_flat_cheb(p, L=15.0, N=70):
    p = dict(DEFAULT, **p)
    D, t = cheb(N); xi = (1 - t) * L / 2; D1 = -2 / L * D; D2 = D1 @ D1; D3 = D2 @ D1; n = N + 1

    def res(z):
        F = z[:n]; H = z[n:]
        F1 = D1 @ F; F2 = D2 @ F; F3 = D3 @ F; H1 = D1 @ H; H2 = D2 @ H
        rF = F3 - _f3(F, F1, F2, H, p); rH = H2 - _h2(F, F1, H, H1, p)
        rF[0] = F[0] - p['S']; rF[1] = F1[0] - p['lam']; rF[N] = F1[N] - 1
        rH[0] = H[0] - 1; rH[N] = H[N]
        return np.hstack([rF, rH])

    e = np.exp(-xi); d = p['lam'] - 1
    z0 = np.hstack([p['S'] + xi + d * (1 - e), e])
    r = root(res, z0, method='hybr', tol=1e-12, options=dict(maxfev=100000))
    F = r.x[:n]; H = r.x[n:]
    return dict(success=bool(r.success), F2_0=(D2 @ F)[0], H1_0=(D1 @ H)[0],
                Cf=p['A2'] * (D2 @ F)[0], Nu=-(p['A6'] + p['Ra']) * (D1 @ H)[0])
