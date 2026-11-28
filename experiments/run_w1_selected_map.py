"""Study script for module `w1_selected` (src/w1_selected.py): computes and writes its result file(s) in results/data/."""
import _bootstrap  # noqa: F401  (adds src/ to sys.path)
from repo_paths import DATA, FIGURES, VERIFY  # noqa: F401
from w1_selected import *  # noqa: F401,F403
out = {}
# convergence / selection checks at representative points
chk = []
for (B, Pr) in [(0.01, 6.2), (0.5, 1.0), (0.8, 2.0), (1.0, 1.0)]:
    r = [thermal(A6_0, B, Pr, L, bct) for L, bct in [(10, "robin"), (14, "robin"), (14, "dirichlet")]]
    chk.append(dict(B=B, Pr=Pr, Nu_robin10=r[0]['Nu'], Nu_robin14=r[1]['Nu'], Nu_dir14=r[2]['Nu'], minH=r[1]['minH'], mu=r[1]['mu']))
out['selection_checks'] = chk
# map of sign(dNu/dA6) for the selected problem
Bs = np.linspace(0, 1.0, 26); Prs = np.array([1, 1.5, 2, 3, 4, 5, 6.2, 7, 8, 10.0]); dA = 0.02
S = np.zeros((len(Prs), len(Bs))); Nu0 = np.zeros_like(S); minH = np.zeros_like(S); ok = np.zeros_like(S, bool)
for i, p in enumerate(Prs):
    for j, b in enumerate(Bs):
        up = thermal(A6_0 * (1 + dA), b, p); dn = thermal(A6_0 * (1 - dA), b, p); c0 = thermal(A6_0, b, p)
        up2 = thermal(A6_0 * (1 + dA), b, p, L=16.0); dn2 = thermal(A6_0 * (1 - dA), b, p, L=16.0)
        S[i, j] = (up['Nu'] - dn['Nu']) / (2 * A6_0 * dA); s2 = (up2['Nu'] - dn2['Nu']) / (2 * A6_0 * dA)
        Nu0[i, j] = c0['Nu']; minH[i, j] = c0['minH']
        ok[i, j] = all(x['status'] == 0 for x in (up, dn, c0, up2, dn2)) and abs(S[i, j] - s2) <= 1e-6 * max(1, abs(s2))
Bc = [critical_B(p) for p in Prs]
out['map'] = dict(B=Bs.tolist(), Pr=Prs.tolist(), slope=S.tolist(), Nu=Nu0.tolist(), minH=minH.tolist(), converged=ok.tolist(),
                  frac_converged=float(ok.mean()), B_critical=Bc, A6=A6_0, phi=PHI, Ra=RA, flow=FLOW)
json.dump(out, open(DATA / "w1_selected.json", "w"), indent=1)
print(json.dumps(out['selection_checks'], indent=1)); print("converged fraction", ok.mean()); print("B_c(Pr)", dict(zip(Prs.tolist(), np.round(Bc, 4))))
print("negative-slope points:", int((S < 0).sum()), " min H over map:", float(minH.min()))
