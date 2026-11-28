"""Full verification: recomputes (does not read back) every number quoted in the paper and prints PASS/FAIL
per claim. Run from the repository root:  python tests/verify_claims.py   (about 1 minute)."""
import _bootstrap  # noqa: F401  (adds src/ to sys.path)
from repo_paths import DATA, FIGURES, VERIFY  # noqa: F401
import math, numpy as np, mpmath as mp
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.integrate import quad
from scipy.special import pbdv
from closures import closure_value, dilute_coeff
from exact_source_solution import Phi, elasticity_exact, mu_star, H_family
from exact_hermite_check import nu_hermite, nu_bvp
from sourcefree_quadrature import w1_flow, w2_flow, nu_and_elasticity
from independent_pressure_solver import parent_solve
from flat_bvp import solve_flat
from curved_bvp import property_ratios
import w1_selected as W1
import verification_tools as T

mp.mp.dps = 30
ok = True
def chk(name, val, target, tol):
    global ok; p = abs(float(val) - target) <= tol; ok &= p
    print(f"{'PASS' if p else 'FAIL'}  {name}: computed {float(val):.10g}, quoted {target}", flush=True)
def chk_true(name, cond):
    global ok; ok &= bool(cond); print(f"{'PASS' if cond else 'FAIL'}  {name}", flush=True)

# ---------------- Section 4: closures
r = 6 / 0.613
chk("r", r, 9.79, 0.005); chk("orientation threshold 1/(r+2)", 1 / (r + 2), 0.085, 5e-4)
for k, v in {"murshed_sphere": 5.43, "murshed_cylinder": 4.34, "coated_sphere": 2.70, "maxwell": 2.24, "coated_cyl_transverse": 1.86,
             "rayleigh2d": 1.63, "hc6": 3.57, "random_cyl": 4.02, "coated_cyl_random": 4.31}.items():
    chk("C_phi " + k, dilute_coeff(k, r, 3.0, 0.1), v, 0.005)
for k, v in {"murshed_sph_printed": 1.345, "murshed_sph": 1.279, "coated_sph": 1.142, "maxwell": 1.116, "murshed_cyl": 1.224,
             "coated_cyl_transverse": 1.098, "rayleigh2d": 1.085, "hc6": 1.184, "random_cyl": 1.206, "coated_cyl_random": 1.222}.items():
    chk("k(0.05) " + k, closure_value(k, 0.05, r, 3.0, 0.1), v, 0.0005)
chk("coated counterexample sphere (r=g=2, h/a=0.5)", dilute_coeff("coated_sphere", 2.0, 2.0, 0.5), 2.53, 0.005)
chk("coated counterexample random cylinder", dilute_coeff("coated_cyl_random", 2.0, 2.0, 0.5), 1.75, 0.005)
chk("zero-layer inflation g(r+2)/(r+2g)", 3 * (r + 2) / (r + 6), 2.24, 0.005)

# ---------------- Section 3: source-free bound
phi = 0.03; f1, L1 = w1_flow(phi); f2, L2 = w2_flow(phi)
Es, okb, rat = [], True, 0.0
for cfg, (fl, L) in (("W1", (f1, L1)), ("W2", (f2, L2))):
    for Pr in (0.7, 2.0, 6.2, 15.0):
        for Ra in (0.0, 0.5, 2.0):
            for A6 in (1.05, 1.3, 1.8):
                e = nu_and_elasticity(cfg, fl, L, A6, Ra, Pr, phi)[1]; Es.append(e); okb &= (0 < e < A6 / (A6 + Ra)); rat = max(rat, e / (A6 / (A6 + Ra)))
chk("72-case min elasticity", min(Es), 0.021, 5e-4); chk("72-case max elasticity", max(Es), 0.342, 5e-4)
chk("72-case max ratio to bound", rat, 0.37, 0.005); chk_true("bound holds in all 72 cases", okb)
Nu, E, _ = nu_and_elasticity("W2", f2, L2, 1.8, 2.0, 0.7, phi)
chk("W2 low-Pr case Nu", Nu, 0.72698, 2e-5); chk("W2 low-Pr case elasticity", E, 0.02419, 2e-5)
f25, L25 = w2_flow(0.05); f15, L15 = w1_flow(0.05)
ks = closure_value("murshed_sph", 0.05, r, 3, 0.1); kc = closure_value("murshed_cyl", 0.05, r, 3, 0.1)
for cfg, fl, L, v in (("W1", f15, L15, 0.86), ("W2", f25, L25, 0.52)):
    ns = nu_and_elasticity(cfg, fl, L, ks, 0.5, 6.2, 0.05)[0]; nc = nu_and_elasticity(cfg, fl, L, kc, 0.5, 6.2, 0.05)[0]
    chk(f"{cfg} dNu% Murshed pair", 100 * (ns - nc) / nc, v, 0.006)
    chk_true(f"{cfg} Corollary 3.2 holds for Murshed pair", 0 < math.log(ns / nc) < math.log((ks + 0.5) / (kc + 0.5)))
d = max(abs(nu_and_elasticity("W2", f2, L2, A6, Ra, Pr, phi)[0] - nu_and_elasticity("W2", f2, L2, A6, Ra, Pr, phi, n=960001)[0])
        for (A6, Ra, Pr) in ((1.8, 2.0, 0.7), (1.05, 0.0, 15.0)))
chk_true(f"quadrature node doubling changes Nu < 3e-6 (max {d:.2e})", d < 3e-6)
chk("truncation H(30)=0 overestimates low-Pr W2 elasticity by ~0.15", T.w2_truncated_elasticity(30.0) - E, 0.15, 0.01)

# ---------------- Section 5.1-5.2: non-uniqueness and selection
mu, eps, D = 0.69, 1 / 1.65, 1.65
cs = -mp.sqrt(2 * eps) * Phi(mu)
chk("Nu* (mu=0.69 example)", -D * cs, 0.41579, 5e-6); chk("Nu for c*/2", -D * cs / 2, 0.2079, 5e-5)
s = solve_ivp(lambda t, y: [y[1], -eps * t * y[1] - mu * eps * y[0]], [0, 40], [1.0, float(cs)], rtol=1e-12, atol=1e-14, dense_output=True, method="DOP853")
chk("closed form vs IVP (max err)", max(abs(s.sol(x)[0] - float(H_family(x, mu, eps, cs))) for x in np.linspace(0, 8, 41)), 0.0, 1e-10)
for L, v in ((24, 0.22936), (96, 0.22907), (192, 0.22905)):
    chk(f"outer amplitude C=0.2, L={L}", T.nu_outer_amplitude(0.2, L, mu, eps, D), v, 6e-6)
chk("outer amplitude C=0.2, exact limit", T.nu_outer_amplitude_limit(0.2, mu, eps, D), 0.229047, 1e-6)
chk("outer amplitude C=0 at L=12", T.nu_outer_amplitude(0.0, 12, mu, eps, D), 0.41579, 5e-6)
fh = T.w2_flow_hypotheses(f2)
chk_true("W2 flow: F' >= 0 (to 1e-12)", fh['min_Fp'] > -1e-12); chk_true("W2 flow: F'' <= 0 on [0,60] (to 1e-12)", fh['max_Fpp'] < 1e-12)
chk("W2 flow: decay rate of F'", fh['rate'], 1.19, 0.01)
sh = T.shifted_fast_mode_W1()
chk_true(f"shifted fast mode: corrected log-ratio varies {sh['var_corr']:.4f} (<0.01) on [8,12]", sh['var_corr'] < 0.01)
chk_true(f"unshifted form: log-ratio drifts {sh['var_unsh']:.2f} (>2) on [8,12]", sh['var_unsh'] > 2)

# ---------------- Section 5.3: start-up
chk("q1 for F=xi equals 2 eps (eps=0.6)", T.q1_exact(0.6), 1.2, 1e-6)
for m, sel in ((0.4, None), (0.69, None), (1.5, None)):
    Hst = T.startup_exact(m, 0.6, T=60.0); Hsel = float(T.H_fast_exact(1.0, m, 0.6))
    chk(f"start-up H(1,60) - selected, mu={m}", Hst - Hsel, 0.0, 2e-5)
chk_true("start-up grows for mu=2.1 (H(1,60) > 100)", T.startup_exact(2.1, 0.6, T=60.0) > 100)
B_c = T.B_c_W1(1.0); chk("W1 B_c at Pr=1", B_c, 2.42, 0.005)
for B, v in ((0.36, 1.44674), (0.6, 1.25170), (1.0, 0.85550)):
    n_st = T.startup_W1_nu(B, 1.0); n_sel = W1.thermal(1.15, B, 1.0)['Nu']
    chk(f"W1 selected Nu, B={B}", n_sel, v, 6e-6); chk(f"W1 start-up Nu(40) - selected, B={B}", n_st - n_sel, 0.0, 1e-4)
chk_true("W1 start-up diverges for B=3 > B_c", abs(T.startup_W1_nu(3.0, 1.0)) > 1e3)
g = T.w2_growth_rates()
chk("W2 start-up growth rate (B=0.2)", g[0.2], 0.16, 0.005); chk("W2 start-up growth rate (B=0.6)", g[0.6], 0.45, 0.005)

# ---------------- Section 5.3: explicit start-up solution for F = xi (Theorem 5.9)
import startup_explicit as SE
for m in (0.4, 0.69, 1.5, 2.1):
    cn = SE.crank_nicolson_startup(0.6, 0.6 * m, T=10.0, report=(2.0, 10.0))
    for t in (2.0, 10.0):
        ex = SE.H_explicit(t, 1.0, m, 0.6)
        chk(f"explicit start-up vs Crank-Nicolson, mu={m}, t={t:g} (relative)", (ex - cn[t]) / ex, 0.0, 3e-6)
for m in (0.0, 0.69, 1.5, 2.1, 2.5):
    chk(f"first moment of H_sel = 1/(eps(2-mu)), mu={m}", SE.first_moment(m, 0.6) * 0.6 * (2 - m), 1.0, 1e-9)
for m in (0.69, 1.5, 2.1):
    for x in (0.5, 1.0, 2.0):
        dev = SE.deviation(15.0, x, m, 0.6) * math.exp(1.2 * 15.0)
        chk(f"limit profile kappa xi exp(-eps xi^2/2), mu={m}, xi={x}, t=15 (relative)", dev / (SE.kappa(m, 0.6) * x * math.exp(-0.3 * x * x)) - 1, 0.0, 1e-7)
chk("kappa (mu=0.69, eps=0.6)", SE.kappa(0.69, 0.6), -0.471785, 1e-6)

# ---------------- Section 5.4: exact solution
chk("mu*(A6/D=1)", mu_star(1.0), 0.3967, 1e-4); chk("mu*(A6/D=0.7)", mu_star(0.7), 0.3198, 1e-4)
chk("mu*(A6/D=0.5)", mu_star(0.5), 0.2546, 1e-4); chk("mu*(A6/D=1.15/1.65)", mu_star(1.15 / 1.65), 0.3189, 1e-4)
chk("elasticity formula vs FD (mu=0.345)", elasticity_exact(0.345, 1.15, 1.65), -0.04628, 1e-5)
chk("Nu*(mu=2.5, eps=D=1)", mp.sqrt(2) * Phi(2.5), 1.434, 5e-4)
chk("Nu*(mu=2.5) equals 6 pi / Gamma(1/4)^2", mp.sqrt(2) * Phi(2.5) - 6 * mp.pi / mp.gamma(0.25) ** 2, 0.0, 1e-25)
chk_true("Nu*(mu=2.5) in certified interval (1.4338, 1.4342)", 1.4338 < mp.sqrt(2) * Phi(2.5) < 1.4342)
for _r, (_a, _b) in ((1.0, (0.39665, 0.39675)), (0.7, (0.31975, 0.31985)), (0.5, (0.25455, 0.25465))):
    chk_true(f"mu*(A6/D={_r}) in certified interval ({_a}, {_b})", _a < mu_star(_r) < _b)
chk_true("Nu* = 0 at odd mu (S = 0): mu = 1, 3, 5", all(abs(mp.gamma(1 - mp.mpf(_m) / 2) * mp.rgamma((1 - mp.mpf(_m)) / 2)) < 1e-25 for _m in (1, 3, 5)))
chk("truncation error D/I(L) for F = xi (mu=0.69, L=4)", 1.65 / quad(lambda _s: math.exp(-(10 / 33) * _s * _s) / float(SE.H_sel(_s, 0.69, 20 / 33)) ** 2, 0, 4.0, limit=400)[0], 0.01050, 5e-5)
chk_true("selected solution changes sign at mu=2.5", T.min_fast_exact(2.5, 1.0) < -0.5)
chk_true("selected solution positive at mu=1.9", T.min_fast_exact(1.9, 1.0) > 0)
chk_true("Nu* < 0 at mu=1.5", Phi(1.5) < 0)
nb, st = nu_bvp(0.4, 0.6, 1.65, 0.5)
chk("Hermite closed form vs BVP (S=0.5)", float(nu_hermite(mp.mpf(0.4), mp.mpf(0.6), mp.mpf(1.65), mp.mpf(0.5))) - nb, 0.0, 1e-9)

# ---------------- Section 5.5: fixed B vs fixed C
for A6, vB, vC in ((1.05, 0.467053, 0.402996), (1.30, 0.323110, 0.434282)):
    D = A6 + 0.5
    chk(f"exact S=0, A6={A6}, fixed B", mp.sqrt(2 * D) * Phi(A6 * 0.6), vB, 1e-6)
    chk(f"exact S=0, A6={A6}, fixed C", mp.sqrt(2 * D) * Phi(1.15 * 0.6), vC, 1e-6)
for (mu0, S, P) in ((0.6, 0.5, 1.0), (1.3, 0.5, 1.0), (0.8, 1.0, 6.2)):
    fd, fm = T.corollary2_check(mu0, S, P)
    chk(f"Corollary 5.14 formula vs FD (mu={mu0}, S={S}, A5Pr={P})", fm - fd, 0.0, 1e-8)
chk("Corollary 5.14: Nu at mu=1 equals A5Pr S (S=0.5, A5Pr=1)", float(nu_hermite(mp.mpf(1), mp.mpf(1) / 1.65, mp.mpf(1.65), mp.mpf(0.5))), 0.5, 1e-12)
thB = T.reversal_W1(1.0, "B"); thC = T.reversal_W1(1.0, "C")
chk("W1 reversal, fixed B, Pr=1", thB, 0.3595, 2e-4); chk("W1 reversal, fixed C, Pr=1", thC, 0.9557, 2e-4)
chk("ratio fixed-C / fixed-B threshold (Pr=1)", thC / thB, 2.66, 0.01)
pr = property_ratios(0.03)
chk("mu at fixed-B threshold (Pr=1)", pr['A1'] * 1.15 * thB / (pr['A2'] * pr['A5']), 0.434, 1e-3)
chk("mu at fixed-C threshold (Pr=1)", pr['A1'] * 1.15 * thC / (pr['A2'] * pr['A5']), 1.153, 1e-3)

# Corollary 5.14 sign condition (numerical evidence only): Q_mu > 0 on a sub-grid where the selected solution is positive
qmin = min(T.Q_corollary2(x, nu) for x in (0.1, 0.5, 1.0, 2.0, 3.0) for nu in (-0.9, -0.5, 0.3, 0.9, 1.2))
chk_true(f"Corollary 5.14: Q > 0 on 25-point sub-grid (min {qmin:.3f})", qmin > 0)

# ---------------- Sections 6-7: far field, benchmarks
for L, v in ((10.0, 1.157631), (240.0, 1.150758)):
    s = parent_solve(5.0, L=L); chk(f"curved sheet K=5, L={L:g} (parent formulation)", -(s.sol(0)[2] - 0.2), v, 6e-7)
for lam, v in ((0.0, 1.232588), (2.0, -1.887307), (5.0, -10.264749)):
    chk(f"flat stagnation F''(0), lambda={lam} (Wang 2008 benchmark)", solve_flat(dict(lam=lam), L=12)[0]['F2_0'], v, 2e-6)
prp = property_ratios(0.02); base = dict(**prp, A6=1.2, Ra=0.5, Pr=3.0, M=1.0, lam=3.0, S=0.5, Gr=0., B=0.0)
n20 = solve_flat(dict(base, Br=0.1, A=0.01), L=20, tol=1e-10)[0]['Nu']; n80 = solve_flat(dict(base, Br=0.1, A=0.01), L=80, tol=1e-10)[0]['Nu']
chk("flat drift slope (L=20..80, B=0)", (n80 - n20) / np.log(4), -0.140, 0.003)
print("\nALL PASS" if ok else "\nSOME FAILED")

import sys as _sys
_sys.exit(0 if ok else 1)
