"""
Curved-surface boundary-layer model of Sandeep et al. (2026) , Eqs. (13)-(16),
with two independent solvers:
  (1) scipy.integrate.solve_bvp  (4th-order Lobatto IIIA collocation, adaptive mesh)
  (2) Chebyshev spectral collocation on [0, L] + Newton (scipy.optimize.root)

Variables: F(xi) stream function, H(xi) temperature, xi in [0, L], R = xi + kappa.

Momentum (fourth order, pressure eliminated):
  A2*(F'''' + 2F'''/R - F''/R^2 + F'/R^3) - A3*M*(F'' + (F' - c_ue)/R)
  - A1*(kappa/R)*(F'F'' - F F''' + (F'^2 - F F'')/R + s_ff * F F'/R^2) + A4*Gr*B(H) = 0
    s_ff = +1 (correct elimination of Eqs. 11-12; agrees with Sajid et al. 2010 / Dawar et al. 2024)
    s_ff = -1 (as printed in Sandeep et al. (2026) Eq. 14)
    B(H) = H' + H/R          (correct elimination)
    B(H) = H'' + H'/R        (as printed in Sandeep et al. (2026) Eq. 14)
    c_ue = 1 for stagnation flow with free stream U_e = a s (Sandeep et al. (2026)), 0 for pure stretching.
Energy (Sandeep et al. (2026) Eq. 13):
  (A6 + Ra)(H'' + H'/R) + A3*Br*M*F'^2 + (A1*A6/A2)*(A*F' + B*H) + A5*Pr*(kappa/R)*F*H' = 0
BCs (Eq. 15): F(0)=S, F'(0)=lam, H(0)=1, F'(L)=Finf, F''(L)=0, H(L)=0
Outputs (Eq. 16): Cf = A1*(F''(0) - F'(0)/kappa),  Nu = -(A6 + Ra)*H'(0)
"""
from repo_paths import DATA, FIGURES, VERIFY  # noqa: F401
import numpy as np
from dataclasses import dataclass, field, asdict
from scipy.integrate import solve_bvp
from scipy.optimize import root


@dataclass
class Params:
    A1: float = 1.0; A2: float = 1.0; A3: float = 1.0; A4: float = 1.0; A5: float = 1.0; A6: float = 1.0
    kappa: float = 1.0; M: float = 0.0; Gr: float = 0.0; Ra: float = 0.0; Br: float = 0.0
    lam: float = 1.0; S: float = 0.0; A: float = 0.0; B: float = 0.0; Pr: float = 1.0
    Finf: float = 1.0          # F'(inf): 1 for stagnation flow, 0 for pure stretching
    c_ue: float = 1.0          # 1 if magnetic term is M(F'-1) (free stream), 0 if M F'
    s_ff: float = 1.0          # +1 derived, -1 printed
    buoy: str = "derived"      # "derived" or "printed"
    energy: bool = True


def _rhs_F4(xi, F, F1, F2, F3, H, H1, H2, p):
    R = xi + p.kappa
    buoy = (H1 + H / R) if p.buoy == "derived" else (H2 + H1 / R)
    rest = (p.A2 * (2 * F3 / R - F2 / R**2 + F1 / R**3)
            - p.A3 * p.M * (F2 + (F1 - p.c_ue) / R)
            - p.A1 * (p.kappa / R) * (F1 * F2 - F * F3 + (F1**2 - F * F2) / R + p.s_ff * F * F1 / R**2)
            + p.A4 * p.Gr * buoy)
    return -rest / p.A2


def _rhs_H2(xi, F, F1, H, H1, p):
    R = xi + p.kappa
    return -((p.A6 + p.Ra) * H1 / R + p.A3 * p.Br * p.M * F1**2
             + p.A1 * p.A6 / p.A2 * (p.A * F1 + p.B * H)
             + p.A5 * p.Pr * (p.kappa / R) * F * H1) / (p.A6 + p.Ra)


def _initial_guess(x, p, eta=1.0):
    e = np.exp(-x / eta)
    d = p.lam - p.Finf
    F1 = p.Finf + d * e
    F = p.S + p.Finf * x + d * eta * (1 - e)
    F2 = -d / eta * e
    F3 = d / eta**2 * e
    H = e; H1 = -e / eta
    return np.vstack([F, F1, F2, F3, H, H1])


# ---------------------------------------------------------------- solver 1: solve_bvp
def solve_collocation(p: Params, L=12.0, tol=1e-8, n0=400, guess=None, max_nodes=300000):
    def ode(x, y):
        F, F1, F2, F3, H, H1 = y
        H2 = _rhs_H2(x, F, F1, H, H1, p) if p.energy else 0 * x
        F4 = _rhs_F4(x, F, F1, F2, F3, H, H1, H2, p)
        return np.vstack([F1, F2, F3, F4, H1, H2])

    def bc(ya, yb):
        return np.array([ya[0] - p.S, ya[1] - p.lam, ya[4] - 1.0,
                         yb[1] - p.Finf, yb[2], yb[4]])

    if guess is None:
        x = np.linspace(0, L, n0); y = _initial_guess(x, p)
    else:
        x, y = guess
        if x[-1] != L:  # rescale previous solution onto new domain
            xn = np.linspace(0, L, n0); y = np.array([np.interp(xn, x, yi) for yi in y]); x = xn
    sol = solve_bvp(ode, bc, x, y, tol=tol, max_nodes=max_nodes)
    y0 = sol.sol(0.0)
    out = dict(status=sol.status, success=sol.success, nodes=sol.x.size,
               F2_0=y0[2], F3_0=y0[3], H1_0=y0[5],
               Cf=p.A1 * (y0[2] - y0[1] / p.kappa),            # Sandeep et al. (2026) Eq. (16) convention (density ratio A1), kept for reconstruction
               Cf_visc=p.A2 * (y0[2] - y0[1] / p.kappa),       # wall shear with mu_nf (A2): physically appropriate
               Nu=-(p.A6 + p.Ra) * y0[5],
               max_res=float(np.max(sol.rms_residuals)) if sol.rms_residuals is not None else np.nan)
    return out, sol


# ---------------------------------------------------------------- solver 2: Chebyshev collocation
def cheb(N):
    """Chebyshev differentiation matrix and Gauss-Lobatto nodes on [-1,1] (Trefethen 2000)."""
    x = np.cos(np.pi * np.arange(N + 1) / N)
    c = np.hstack([2, np.ones(N - 1), 2]) * (-1) ** np.arange(N + 1)
    X = np.tile(x, (N + 1, 1)).T
    dX = X - X.T
    D = np.outer(c, 1 / c) / (dX + np.eye(N + 1))
    D = D - np.diag(D.sum(axis=1))
    return D, x


def solve_chebyshev(p: Params, L=12.0, N=80, guess=None, tol=1e-11):
    D, t = cheb(N)
    xi = (1 - t) * L / 2          # t=1 -> xi=0, t=-1 -> xi=L
    D1 = -2 / L * D
    D2 = D1 @ D1; D3 = D2 @ D1; D4 = D3 @ D1
    i0 = 0; iL = N                 # indices of xi=0 and xi=L
    n = N + 1

    def residual(z):
        F = z[:n]; H = z[n:]
        F1 = D1 @ F; F2 = D2 @ F; F3 = D3 @ F; F4 = D4 @ F
        H1 = D1 @ H; H2 = D2 @ H
        if p.energy:
            rH = H2 - _rhs_H2(xi, F, F1, H, H1, p)
        else:
            rH = H - np.exp(-xi)
        rF = F4 - _rhs_F4(xi, F, F1, F2, F3, H, H1, H2, p)
        # replace rows by boundary conditions (4 for F, 2 for H)
        rF = rF.copy(); rH = rH.copy()
        rF[i0] = F[i0] - p.S
        rF[i0 + 1] = F1[i0] - p.lam
        rF[iL] = F1[iL] - p.Finf
        rF[iL - 1] = F2[iL]
        rH[i0] = H[i0] - 1.0
        rH[iL] = H[iL]
        return np.hstack([rF, rH])

    if guess is None:
        g = _initial_guess(xi, p); z0 = np.hstack([g[0], g[4]])
    else:
        xg, yg = guess
        z0 = np.hstack([np.interp(xi, xg, yg[0]), np.interp(xi, xg, yg[4])])
    r = root(residual, z0, method="hybr", tol=tol, options=dict(maxfev=200000))
    F = r.x[:n]; H = r.x[n:]
    F1 = D1 @ F; F2 = D2 @ F; H1 = D1 @ H
    out = dict(success=bool(r.success), res_norm=float(np.max(np.abs(residual(r.x)))),
               F2_0=F2[i0], H1_0=H1[i0],
               Cf=p.A1 * (F2[i0] - F1[i0] / p.kappa), Nu=-(p.A6 + p.Ra) * H1[i0])
    return out, (xi, F, H)


# ---------------------------------------------------------------- nanofluid property ratios
FE3O4 = dict(sig=25e3, beta=1.3e-5, k=6.0, rho=5200.0, cp=670.0)        # Sandeep et al. (2026) Table 1
WATER = dict(sig=0.005, beta=21e-5, k=0.613, rho=997.1, cp=4197.0)


def property_ratios(phi, part=FE3O4, fl=WATER):
    """A1..A5 exactly as Sandeep et al. (2026) Eq. (10)."""
    A1 = 1 - phi + phi * part['rho'] / fl['rho']
    A2 = (1 - phi) ** -2.5
    s = part['sig'] / fl['sig']
    A3 = 1 + 3 * (s - 1) * phi / ((s + 2) - (s - 1) * phi)
    A4 = 1 - phi + phi * (part['rho'] * part['beta']) / (fl['rho'] * fl['beta'])
    A5 = 1 - phi + phi * (part['rho'] * part['cp']) / (fl['rho'] * fl['cp'])
    return dict(A1=A1, A2=A2, A3=A3, A4=A4, A5=A5)
