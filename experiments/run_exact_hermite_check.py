"""Study script for module `exact_hermite_check` (src/exact_hermite_check.py): computes and writes its result file(s) in results/data/."""
import _bootstrap  # noqa: F401  (adds src/ to sys.path)
from repo_paths import DATA, FIGURES, VERIFY  # noqa: F401
from exact_hermite_check import *  # noqa: F401,F403
rows = []
for (mu, eps, D, S) in [(0.0, 0.6, 1.65, 0.0), (0.4, 0.6, 1.65, 0.0), (0.69, 0.60606, 1.65, 0.0), (1.5, 0.6, 1.65, 0.0),
                      (0.4, 0.6, 1.65, 0.5), (0.9, 2.0, 1.2, 0.5), (1.5, 1.0, 1.0, 1.0), (2.5, 1.0, 1.0, 1.0)]:
  nh = nu_hermite(mp.mpf(mu), mp.mpf(eps), mp.mpf(D), mp.mpf(S)); nb, st = nu_bvp(mu, eps, D, S)
  ng = nu_gamma(mp.mpf(mu), mp.mpf(eps), mp.mpf(D)) if S == 0 else None
  rows.append(dict(mu=mu, eps=eps, D=D, S=S, Nu_hermite=float(nh), Nu_gamma=None if ng is None else float(ng), Nu_bvp=nb, bvp_status=st))
json.dump(rows, open(DATA / "exact_hermite_check.json", "w"), indent=1)
for r in rows: print(r)
