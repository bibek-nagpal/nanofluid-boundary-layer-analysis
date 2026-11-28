"""Version-3 checks for the positive-source (B > 0) analysis.

  (1) Exact case F = xi (lambda = 1, S = 0): sign structure of the selected solution and of Nu* over
      0 <= mu <= 4 (positivity iff mu < 2; Nu* > 0 iff mu < 1; sign changes for mu > 2).
  (2) Slow-mode amplitude as additional data: with outer data H(L) = C L^(-mu), Nu -> Nu*(C), an exact
      linear function of C (C = 0 is the selected solution).
  (3) Fast-mode asymptotics with the shift: W1 flow (lambda = 3), F = xi + delta + exp. small;
      the fast solution / [(xi+delta)^(mu-1) exp(-eps (xi+delta)^2/2)] tends to a constant.
  (4) Cold start-up transient H_t = H'' + eps F H' + q H, H(x,0) = 0, H(0,t) = 1:
      exact flow (S = 0) and W1 flow; long-time limit = selected solution when q < q_1, growth when q > q_1.
  (5) Principal eigenvalue q_1 for W1 (Liouville transform, finite differences) -> B_c(Pr).
  (6) Hypotheses of Proposition 5.1(b) for the W2 flow: F' > 0, F'' < 0, exponential approach to F_inf.
Writes results/data/selection_checks.json.
"""
import _bootstrap  # noqa: F401  (adds src/ to sys.path)
from repo_paths import DATA, FIGURES, VERIFY  # noqa: F401
import json, math, numpy as np, mpmath as mp
from scipy.integrate import solve_ivp
from scipy.special import pbdv
from scipy.sparse import diags, identity
from scipy.sparse.linalg import splu
from scipy.linalg import eigh_tridiagonal
from curved_bvp import property_ratios
from sourcefree_quadrature import w1_flow, w2_flow
import w1_selected as W1

mp.mp.dps = 30
OUT = {}


def Phi(mu):
    return mp.gamma(1 - mp.mpf(mu) / 2) * mp.rgamma((1 - mp.mpf(mu)) / 2)


def H_fast_exact(xi, mu, eps):
    """normalized fast solution for F = xi via parabolic-cylinder functions (independent of the Hermite code)."""
    z = math.sqrt(eps) * np.asarray(xi, float)
    return np.exp(-z * z / 4) * pbdv(mu - 1, z)[0] / pbdv(mu - 1, 0.0)[0]


# ---------------- (1) sign structure, exact case
eps, D = 1.0, 1.0
rows = []
for mu in (0.0, 0.5, 0.9, 1.0, 1.5, 1.9, 2.5, 3.0, 3.5):
    xs = np.linspace(0, 12, 6001); H = H_fast_exact(xs, mu, eps)
    Nu = float(D * mp.sqrt(2 * eps) * Phi(mu))
    rows.append(dict(mu=mu, Nu=Nu, min_H=float(H.min()), sign_changes=int(np.sum(np.diff(np.sign(H[np.abs(H) > 1e-14])) != 0))))
OUT['exact_sign_structure'] = rows

# ---------------- (2) outer data H(L) = C L^-mu
mu, eps, D = 0.69, 1 / 1.65, 1.65
AE = mp.gamma(0.5) / mp.gamma((1 - mp.mpf(mu)) / 2) * (eps / 2) ** (-mu / 2)
AO = mp.gamma(1.5) / mp.gamma(1 - mp.mpf(mu) / 2) * (eps / 2) ** (-(mu + 1) / 2)
rows = []
for C in (0.0, 0.2):
    for L in (12, 24, 48, 96, 192):
        E = mp.hyp1f1(mu / 2, 0.5, -eps * L * L / 2); O = L * mp.hyp1f1((mu + 1) / 2, 1.5, -eps * L * L / 2)
        c = (C * mp.mpf(L) ** (-mu) - E) / O
        rows.append(dict(C=C, L=L, Nu=float(-D * c)))
    rows.append(dict(C=C, L="inf", Nu=float(-D * (C - AE) / AO)))
OUT['outer_amplitude'] = dict(rows=rows, A_E=float(AE), A_O=float(AO), dNu_dC=float(-D / AO))

# ---------------- (3) shifted fast mode in the W1 flow
phi = 0.03; pr = property_ratios(phi); fl, Lf = w1_flow(phi)
delta = float(fl.sol(Lf)[0] - Lf)
A6, Ra, Pr, B = 1.15, 0.5, 1.0, 0.6
D = A6 + Ra; eps = pr['A5'] * Pr / D; q = pr['A1'] * A6 * B / (pr['A2'] * D); mu = q / eps
F = lambda x: float(fl.sol(x)[0]) if x <= Lf else x + delta
# fast solution by backward integration of the Riccati variable y = H'/H from far out (asymptotic start)
L0 = 13.0; y0 = -eps * F(L0) + (mu - 1) / F(L0)
sol = solve_ivp(lambda x, y: [-y[0] ** 2 - eps * F(x) * y[0] - q], [L0, 0.0], [y0], rtol=1e-11, atol=1e-13, dense_output=True, method="DOP853")
xs = np.linspace(0, L0, 2601); lnH = np.concatenate([[0], np.cumsum(0.5 * (sol.sol(xs[1:])[0] + sol.sol(xs[:-1])[0]) * np.diff(xs))])
rat = []
for x in (4.0, 6.0, 8.0, 10.0, 12.0):
    i = int(round(x / (xs[1] - xs[0])))
    corr = (mu - 1) * math.log(x + delta) - eps * (x + delta) ** 2 / 2
    unsh = (mu - 1) * math.log(x) - eps * x * x / 2
    rat.append(dict(xi=x, log_ratio_corrected=float(lnH[i] - corr), log_ratio_unshifted=float(lnH[i] - unsh)))
OUT['shifted_fast_mode_W1'] = dict(delta=delta, mu=mu, eps=eps, rows=rat)


# ---------------- (4) cold start-up transient
def startup(Ffun, eps, q, L=12.0, N=2400, dt=0.01, T=60.0, report=(2, 10, 30, 60), x_probe=1.0):
    x = np.linspace(0, L, N + 1); h = x[1] - x[0]; xi = x[1:-1]; b = eps * Ffun(xi)
    lo = 1 / h ** 2 - b / (2 * h); up = 1 / h ** 2 + b / (2 * h)
    A = diags([lo[1:], np.full(N - 1, -2 / h ** 2 + q), up[:-1]], [-1, 0, 1], format="csc")
    g = np.zeros(N - 1); g[0] = lo[0]           # H(0) = 1
    I = identity(N - 1, format="csc"); lu = splu((I - 0.5 * dt * A).tocsc()); Bm = I + 0.5 * dt * A
    H = np.zeros(N - 1); out = []; steps = int(round(T / dt)); rep = {int(round(r / dt)) for r in report}
    lu_be = splu((I - 0.25 * dt * A).tocsc())      # backward-Euler quarter steps (Rannacher start-up)
    for n in range(1, steps + 1):
        if n <= 2:   # Rannacher start: first two steps as eight backward-Euler quarter steps, damping the wall jump
            H = lu_be.solve(H + 0.25 * dt * g); H = lu_be.solve(H + 0.25 * dt * g)
            H = lu_be.solve(H + 0.25 * dt * g); H = lu_be.solve(H + 0.25 * dt * g)
        else:
            H = lu.solve(Bm @ H + dt * g)
        if n in rep:
            out.append(dict(t=n * dt, H_probe=float(np.interp(x_probe, xi, H)), Nu_over_D=float(-(-3 + 4 * H[0] - H[1]) / (2 * h))))
    from scipy.sparse.linalg import spsolve
    Hs = spsolve(A.tocsc(), -g)                 # steady state of the same discretization
    return out, float(-(-3 + 4 * Hs[0] - Hs[1]) / (2 * h))


rows = []
for mu in (0.4, 0.69, 1.5, 2.1):
    eps = 0.6; q = mu * eps
    hist, _ = startup(lambda s: s, eps, q)
    sel = float(H_fast_exact(1.0, mu, eps))
    hist24, _ = startup(lambda s: s, eps, q, L=24.0, N=4800, report=(60,))
    rows.append(dict(mu=mu, selected_H_at_1=sel, history=hist, L24_H_at_1_t60=hist24[-1]['H_probe']))
OUT['startup_exact'] = rows

Fv = np.vectorize(F)
rows = []
for (Pr, B) in ((1.0, 0.36), (1.0, 0.6), (1.0, 1.0), (2.0, 0.84), (1.0, 3.0)):
    D = A6 + Ra; eps = pr['A5'] * Pr / D; q = pr['A1'] * A6 * B / (pr['A2'] * D)
    hist, nss = startup(Fv, eps, q, L=12.0, N=2400, dt=0.01, T=40.0, report=(5, 10, 20, 40))
    _, nss2 = startup(Fv, eps, q, L=12.0, N=4800, dt=0.01, T=0.01, report=())
    sel = W1.thermal(A6, B, Pr)['Nu']
    rows.append(dict(Pr=Pr, B=B, q=q, Nu_selected=sel, Nu_startup=[dict(t=r['t'], Nu=D * r['Nu_over_D']) for r in hist],
                     Nu_discrete_steady_N2400=D * nss, Nu_discrete_steady_N4800=D * nss2,
                     Nu_discrete_steady_richardson=D * (4 * nss2 - nss) / 3))
OUT['startup_W1'] = rows


# ---------------- (5) principal eigenvalue q1 (Liouville transform H = exp(-eps*int F/2) w)
def q1_W1(Pr, h=0.005, L=12.0):
    D = A6 + Ra; eps = pr['A5'] * Pr / D
    x = np.arange(h, L, h); ff = fl.sol(x)[0]; fp = fl.sol(x)[1]
    V = eps * fp / 2 + eps ** 2 * ff ** 2 / 4
    lam = eigh_tridiagonal(2 / h ** 2 + V, -np.ones(len(x) - 1) / h ** 2, select='i', select_range=(0, 0))[0][0]
    return float(lam), float(lam * D * pr['A2'] / (pr['A1'] * A6))


OUT['principal_eigenvalue_W1'] = [dict(Pr=p, q1=q1_W1(p)[0], B_c=q1_W1(p)[1]) for p in (1.0, 1.5, 2.0, 3.0)]
# exact case check: q1 = 2 eps
eps = 0.6; h = 0.005; x = np.arange(h, 14, h)
lam = eigh_tridiagonal(2 / h ** 2 + eps / 2 + eps ** 2 * x ** 2 / 4, -np.ones(len(x) - 1) / h ** 2, select='i', select_range=(0, 0))[0][0]
OUT['principal_eigenvalue_exact'] = dict(eps=eps, q1_numerical=float(lam), q1_exact=2 * eps)

# ---------------- (6) W2 flow hypotheses
f2, L2 = w2_flow(0.03)
xs = np.linspace(0, L2, 24001); Y = f2.sol(xs)
Fp, Fpp = Y[1], Y[2]
sel = (xs > 5) & (xs < 25)
rate = -np.polyfit(xs[sel], np.log(np.abs(Fp[sel])), 1)[0]
OUT['W2_flow_hypotheses'] = dict(F0=float(Y[0][0]), Finf=float(Y[0][-1]), min_Fp=float(Fp.min()), max_Fpp=float(Fpp[xs < 60].max()),
                                 Fp_at_30=float(Fp[np.searchsorted(xs, 30)]), exp_decay_rate_Fp=float(rate))

json.dump(OUT, open(DATA / "selection_checks.json", "w"), indent=1, default=float)
print(json.dumps(OUT, indent=1, default=float))
