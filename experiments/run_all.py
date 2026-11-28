"""Runs every study script in dependency order, then the figure scripts, the symbolic checks and the
full verification. Usage, from the repository root:

    python experiments/run_all.py            # full reproduction (about 30 min on one core)
    python experiments/run_all.py --skip-slow  # omit the W1 reversal map (about 17 min); reuses results/data/w1_selected.json

Each script's console output goes to results/logs/<script>.log (not version-controlled).
Scripts whose console output is itself the result write it to results/data/<name>.txt.
"""
import subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"; LOGS = ROOT / "results" / "logs"; DATA = ROOT / "results" / "data"
VERIFY = ROOT / "results" / "verification"
for d in (LOGS, DATA, VERIFY):
    d.mkdir(parents=True, exist_ok=True)

# (script, approximate runtime in s on one core, file receiving its console output if that is the result)
STEPS = [
    ("run_bench_flow.py", 40, "bench_flow.txt"),
    ("run_bench_truncation.py", 30, None),
    ("run_independent_pressure_solver.py", 10, None),
    ("run_farfield_precise.py", 120, None),
    ("run_wellposedness.py", 270, None),
    ("run_energy_curved_drift.py", 5, None),
    ("run_sourcefree_quadrature.py", 15, None),
    ("run_pairs_sourcefree.py", 15, None),
    ("run_quadrature_refinement.py", 15, None),
    ("run_exact_source_solution.py", 5, None),
    ("run_exact_hermite_check.py", 5, None),
    ("run_w1_selected_map.py", 800, None),      # slow: fixed-B reversal map (Fig. 5b)
    ("run_selection_checks.py", 15, None),
    ("run_startup_explicit.py", 5, None),        # explicit start-up solution for F = xi (Theorem 5.9)
    ("run_fixed_source_comparison.py", 40, None),
    ("run_corollary2_grid.py", 300, None),       # numerical evidence for the sign condition in Corollary 5.14
    ("run_w1_reversal_thresholds.py", 90, None),
    ("run_w2_startup.py", 10, None),
    ("make_figures_part1.py", 10, None),
    ("make_figures_part2.py", 10, None),
    ("symbolic/eliminate_pressure.py", 30, "symbolic_eliminate_pressure.txt"),
    ("symbolic/closure_limits.py", 60, "symbolic_closure_limits.txt"),
    ("symbolic/dilute_ranking.py", 10, "symbolic_dilute_ranking.txt"),
    ("symbolic/jensen_check.py", 2, "symbolic_jensen_check.txt"),
]


def run(script, capture):
    log = LOGS / (Path(script).stem + ".log")
    t0 = time.time()
    with open(log, "w") as fh:
        r = subprocess.run([sys.executable, str(EXP / script)], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        fh.write(r.stdout)
    if capture:
        (DATA / capture).write_text(r.stdout)
    print(f"{'ok ' if r.returncode == 0 else 'ERR'}  {script:42s} {time.time() - t0:7.1f} s", flush=True)
    if r.returncode != 0:
        print(r.stdout[-3000:]); sys.exit(1)


if __name__ == "__main__":
    skip = "--skip-slow" in sys.argv
    for script, _, cap in STEPS:
        if skip and script == "run_w1_selected_map.py" and (DATA / "w1_selected.json").exists():
            print(f"skip {script}"); continue
        run(script, cap)
    r = subprocess.run([sys.executable, str(ROOT / "tests" / "verify_claims.py")], cwd=ROOT, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True)
    (VERIFY / "verify_claims_output.txt").write_text(r.stdout)
    print(r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "no verification output")
    sys.exit(r.returncode if "ALL PASS" in r.stdout else 1)
