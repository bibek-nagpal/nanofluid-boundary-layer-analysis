"""Study script for module `w2_unsteady` (src/w2_unsteady.py): computes and writes its result file(s) in results/data/."""
import _bootstrap  # noqa: F401  (adds src/ to sys.path)
from repo_paths import DATA, FIGURES, VERIFY  # noqa: F401
from w2_unsteady import *  # noqa: F401,F403
res = {str(B): run(B) for B in (0.0, 0.2, 0.6)}
for r in res.values():  # far-field growth rate d ln|H(100,t)|/dt over the last 20 time units
    h = r["history"]; r["growth_rate_xi100"] = math.log(abs(h[-1]["H_at_100"]) / abs(h[-3]["H_at_100"])) / (h[-1]["t"] - h[-3]["t"])
json.dump(res, open(DATA / "w2_unsteady.json", "w"), indent=1)
for B, r in res.items():
    print("B=", B, "q=", round(r["q"], 4), "growth rate", round(r["growth_rate_xi100"], 4), [(h["t"], round(h["Nu"], 4), round(h["maxH"], 3)) for h in r["history"][::4]])
