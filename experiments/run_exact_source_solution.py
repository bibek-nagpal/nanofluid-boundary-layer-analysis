"""Study script for module `exact_source_solution` (src/exact_source_solution.py): computes and writes its result file(s) in results/data/."""
import _bootstrap  # noqa: F401  (adds src/ to sys.path)
from repo_paths import DATA, FIGURES, VERIFY  # noqa: F401
from exact_source_solution import *  # noqa: F401,F403
out = {}
# 1. non-uniqueness example and check of the closed form against an IVP and BVP
A6, Ra, A5Pr, A1, A2, B = 1.15, 0.5, 1.0, 1.0, 1.0, 0.6
D = A6 + Ra; eps = A5Pr / D; q = A1 * A6 * B / (A2 * D); mu = q / eps
cs = -mp.sqrt(2 * eps) * Phi(mu)
fam = []
for frac in (1.0, 0.5, 0.0):
    c = cs * frac
    vals = [float(H_family(x, mu, eps, c)) for x in (0, 1, 10, 100, 1000)]
    fam.append(dict(c=float(c), Nu=float(-D * c), H=vals))
sol = solve_ivp(lambda t, y: [y[1], -eps * t * y[1] - q * y[0]], [0, 60], [1.0, float(cs)], rtol=1e-12, atol=1e-14,
                dense_output=True, method='DOP853')
xs = np.linspace(0, 8, 81)
ivp_err = max(abs(sol.sol(x)[0] - float(H_family(x, mu, eps, cs))) for x in xs)
# finite cutoff H(L)=0 selects c*:
cut = {}
for L in (6, 8, 12, 24):
    E = mp.hyp1f1(mu / 2, 0.5, -eps * L**2 / 2); O = L * mp.hyp1f1((mu + 1) / 2, 1.5, -eps * L**2 / 2)
    cut[str(L)] = float(-E / O)
out['nonuniqueness_example'] = dict(mu=float(mu), eps=float(eps), c_star=float(cs), Nu_star=float(-D * cs), family=fam,
                                   ivp_vs_closed_form_max_err=float(ivp_err), cutoff_selected_c=cut)
# 2. selected Nu(mu) and its limits
out['limits'] = dict(Nu_mu0_over_sqrt=float(Phi(0)), one_over_sqrt_pi=float(1 / mp.sqrt(mp.pi)),
                     Phi_mu_1=float(Phi(mp.mpf(1) - mp.mpf('1e-12'))),
                     Phi_near_2=float(Phi(mp.mpf(2) - mp.mpf('1e-6'))))
# 3. reversal threshold mu*(A6/D) and check of elasticity formula by finite differences
th = {}
for ratio in (1.0, 0.9, 0.7, 0.5, 0.3, 0.1):
    th[str(ratio)] = float(mu_star(ratio))
out['mu_star_vs_A6_over_D'] = th
fd = []
for (A6, Ra, B, A5Pr) in [(1.15, 0.5, 0.3, 1.0), (1.15, 0.5, 0.6, 1.0), (1.3, 0.0, 0.5, 2.0), (1.05, 2.0, 0.9, 1.5)]:
    def nu(a6):
        D = a6 + Ra; m = a6 * B / A5Pr
        return nu_selected(m, A5Pr, D)
    h = mp.mpf('1e-7')
    e_fd = (mp.log(nu(A6 * (1 + h))) - mp.log(nu(A6 * (1 - h)))) / (mp.log(1 + h) - mp.log(1 - h))
    D = A6 + Ra; m = A6 * B / A5Pr
    fd.append(dict(A6=A6, Ra=Ra, B=B, A5Pr=A5Pr, mu=float(m), elasticity_formula=float(elasticity_exact(m, A6, D)),
                   elasticity_fd=float(e_fd)))
out['elasticity_formula_check'] = fd
# 4. BVP check: lambda=1 flat flow solved numerically (F=xi exactly), selected via H(L)=0 and via Robin
A6, Ra, Pr, B = 1.15, 0.5, 1.0, 0.6
D = A6 + Ra; eps = Pr / D; q = A6 * B / D; mu = q / eps
rows = []
for L in (8.0, 12.0):
    for bc_type in ("dirichlet", "robin"):
        def ode(t, y): return np.vstack([y[1], -eps * t * y[1] - q * y[0]])
        def bc(ya, yb):
            if bc_type == "dirichlet": return np.array([ya[0] - 1, yb[0]])
            return np.array([ya[0] - 1, yb[1] - (-eps * L + (mu - 1) / L) * yb[0]])
        t = np.linspace(0, L, 400); s = solve_bvp(ode, bc, t, np.vstack([np.exp(-t), -np.exp(-t)]), tol=1e-11, max_nodes=100000)
        rows.append(dict(L=L, bc=bc_type, Nu=float(-D * s.sol(0)[1]), status=int(s.status)))
out['bvp_vs_exact'] = dict(exact=float(nu_selected(mu, Pr, D)), rows=rows)
json.dump(out, open(DATA / "exact_source_solution.json", "w"), indent=1)
print(json.dumps(out, indent=1))
