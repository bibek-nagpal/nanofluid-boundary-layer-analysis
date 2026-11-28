"""Study script for module `sourcefree_quadrature` (src/sourcefree_quadrature.py): computes and writes its result file(s) in results/data/."""
import _bootstrap  # noqa: F401  (adds src/ to sys.path)
from repo_paths import DATA, FIGURES, VERIFY  # noqa: F401
from sourcefree_quadrature import *  # noqa: F401,F403
out = {}
phi = 0.03
f1, L1 = w1_flow(phi); f2, L2 = w2_flow(phi)
f2b, L2b = w2_flow(phi, L=240.0)
out['W2_flow_check'] = dict(Finf_L120=float(f2.sol(120)[0]), Finf_L240=float(f2b.sol(240)[0]),
                            Fpp0_L120=float(f2.sol(0)[2]), Fpp0_L240=float(f2b.sol(0)[2]))
grid = []
for cfg, (fl, L) in (("W1", (f1, L1)), ("W2", (f2, L2))):
    for Pr in (0.7, 2.0, 6.2, 15.0):
        for Ra in (0.0, 0.5, 2.0):
            for A6 in (1.05, 1.3, 1.8):
                Nu, E, ub = nu_and_elasticity(cfg, fl, L, A6, Ra, Pr, phi)
                # finite-difference cross-check of the exact elasticity formula
                h = 1e-5
                up = nu_and_elasticity(cfg, fl, L, A6 * (1 + h), Ra, Pr, phi)[0]; dn = nu_and_elasticity(cfg, fl, L, A6 * (1 - h), Ra, Pr, phi)[0]
                Efd = (np.log(up) - np.log(dn)) / (np.log1p(h) - np.log1p(-h))
                grid.append(dict(cfg=cfg, Pr=Pr, Ra=Ra, A6=A6, Nu=Nu, elasticity=E, elasticity_fd=Efd, mean_u=ub,
                                 bound=A6 / (A6 + Ra), ok=bool(0 < E < A6 / (A6 + Ra))))
# W2 tail-robustness: same case with flow domain 240
Nu120 = nu_and_elasticity("W2", f2, L2, 1.8, 2.0, 0.7, phi); Nu240 = nu_and_elasticity("W2", f2b, L2b, 1.8, 2.0, 0.7, phi)
out['W2_lowPr_case'] = dict(Nu_L120=Nu120[0], Nu_L240=Nu240[0], E_L120=Nu120[1], E_L240=Nu240[1])
out['grid'] = grid
E = [g['elasticity'] for g in grid]
out['summary'] = dict(n=len(grid), all_ok=all(g['ok'] for g in grid), min=min(E), max=max(E),
                      max_ratio_to_bound=max(g['elasticity'] / g['bound'] for g in grid),
                      max_formula_vs_fd=max(abs(g['elasticity'] - g['elasticity_fd']) for g in grid))
json.dump(out, open(DATA / "sourcefree_quadrature.json", "w"), indent=1, default=float)
print(json.dumps(out['summary'], indent=1, default=float)); print(out['W2_flow_check']); print(out['W2_lowPr_case'])
