"""Study script for module `independent_pressure_solver` (src/independent_pressure_solver.py): computes and writes its result file(s) in results/data/."""
import _bootstrap  # noqa: F401  (adds src/ to sys.path)
from repo_paths import DATA, FIGURES, VERIFY  # noqa: F401
from independent_pressure_solver import *  # noqa: F401,F403
out = {}
bench = []
for K in (5.0, 10.0, 30.0):
    for L in (10.0, 60.0, 240.0):
        s = parent_solve(K, L=L)
        elim, _ = solve_collocation(Params(kappa=K, lam=1., Finf=0., c_ue=0., energy=False), L=L, tol=1e-10, n0=800)
        bench.append(dict(K=K, L=L, parent=float(-(s.sol(0)[2] - 1 / K)), eliminated=float(-elim['Cf']),
                          parent_status=int(s.status), parent_max_res=float(np.max(s.rms_residuals))))
out['curved_benchmark_two_formulations'] = bench
# W2 flow, phi=0.03
pr = property_ratios(0.03)
s = parent_solve(5.0, lam=1.0, S=0.5, M=1.0, c=0.0, A=(pr['A1'], pr['A2'], pr['A3']), L=120.0)
p = Params(**{k: pr[k] for k in ('A1', 'A2', 'A3', 'A4', 'A5')}, A6=1.0, kappa=5., lam=1., S=0.5, Finf=0., c_ue=0., M=1., energy=False)
e, se = solve_collocation(p, L=120.0, tol=1e-10, n0=800)
xs = np.linspace(0, 120, 2001)
out['W2_flow_two_formulations'] = dict(Fpp0_parent=float(s.sol(0)[2]), Fpp0_elim=float(e['F2_0']),
                                       Finf_parent=float(s.sol(120)[0]), Finf_elim=float(se.sol(120)[0]),
                                       max_abs_F_diff=float(np.max(np.abs(s.sol(xs)[0] - se.sol(xs)[0]))))
# Chebyshev acceptance records: residual norm and resolution study at L=20 (W2-type and benchmark)
cheb = []
for N in (60, 90, 120, 160):
    o, _ = solve_chebyshev(Params(kappa=5., lam=1., Finf=0., c_ue=0., energy=False), L=10.0, N=N)
    cheb.append(dict(case="curved sheet K=5, L=10", N=N, value=float(-o['Cf']), res_norm=o['res_norm'], flag=o['success']))
for N in (80, 120, 160):
    p2 = Params(**pr, A6=1.15, kappa=5., lam=1., S=0.5, Finf=0., c_ue=0., M=1., Gr=0., Ra=0.5, Br=0., A=0., B=0., Pr=6.2)
    o, _ = solve_chebyshev(p2, L=20.0, N=N); c2, _ = solve_collocation(p2, L=20.0, tol=1e-10)
    cheb.append(dict(case="W2 source-free Pr=6.2, L=20", N=N, value=float(o['Nu']), bvp=float(c2['Nu']), res_norm=o['res_norm'], flag=o['success']))
out['chebyshev_acceptance'] = cheb
json.dump(out, open(DATA / "independent_pressure_solver.json", "w"), indent=1)
print(json.dumps(out, indent=1))
