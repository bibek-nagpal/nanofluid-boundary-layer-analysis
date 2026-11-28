# Reproducibility guide

## 1. Environment
- Python ≥ 3.10 with NumPy, SciPy, mpmath and Matplotlib; SymPy is needed only for `experiments/symbolic/`.
- Tested with the versions in `requirements-lock.txt`, on Linux x86_64, single core.
- No compiled extensions, GPUs, network access or random numbers are used. Results are deterministic up to floating-point differences between BLAS/LAPACK builds.
- All paths are repository-relative (`src/repo_paths.py`).

## 2. Commands and runtimes
| Command | What it does | Time |
|---|---|---|
| `python tests/test_quick.py` | Representative subset of the paper's numbers | ≈5 s |
| `python tests/verify_claims.py` | Recomputes every number quoted in the paper, from formulas or fresh solves (no stored output is read) | ≈1 min |
| `python experiments/run_all.py` | All studies, figures, symbolic checks, then the verification | ≈30 min |
| `python experiments/run_all.py --skip-slow` | Same, but reuses `results/data/w1_selected.json` | ≈17 min |
| `cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main` | Builds `paper/main.pdf` with the IMA class `ima-authoring-template.cls` (included) | <1 min |

Individual scripts can be run on their own (`python experiments/<script>.py`). Their dependencies are listed in §4.

## 3. Numerical settings and tolerances
| Item | Setting | Accuracy evidence |
|---|---|---|
| Momentum BVPs (`scipy.integrate.solve_bvp`) | tol 1e-8 to 1e-11; domain 10–320 as stated | eliminated vs pressure-retaining formulations agree to 1.5e-12 (`independent_pressure_solver.json`) |
| Chebyshev cross-check | N = 60, 90; accepted only if residual ≤ 1e-7 and resolutions agree | agreement 4e-10 at K = 5, L = 10 |
| Source-free quadrature (Prop. 3.1) | trapezoidal, 160 001 (W1) / 480 001 (W2) nodes, analytic tails | node doubling changes Nu < 3e-6, elasticity < 5e-7 (`quadrature_refinement.json`) |
| Selected thermal BVP (B > 0) | `solve_bvp` tol 1e-10, Robin far-field condition at L = 12 | vs H(L) = 0: < 1e-12 in Nu; L = 12 vs 16 slopes < 1e-9 |
| Exact formulas | mpmath, 30 digits | Hermite formula vs BVP 3e-14 (`exact_hermite_check.json`) |
| Principal eigenvalues | second-order finite differences, step 0.005 | q₁ = 2ε reproduced to 1e-6 |
| Start-up problems | Crank–Nicolson, dt = 0.01, N = 2400, backward-Euler start | vs discrete steady state 1e-11; Richardson extrapolation vs BVP 1.3e-7 |
| Explicit start-up solution (Theorem 5.9) | adaptive quadrature (`scipy.integrate.quad`, rel. tol 1e-12) of the image-kernel formula | vs Crank–Nicolson: relative 3e-6; limit profile at t = 15: 1e-7 |
| Reversal thresholds | central difference (relative step 1e-4), Brent, xtol 1e-7 | L = 12 vs 16 |
| W2 start-up (Remark 5.12) | Crank–Nicolson, uniform grid, L = 600 | illustrative only; plateau value varies ≈0.01 with resolution |

`tests/verify_claims.py` checks each quoted number against the value printed in the paper, at the rounding used there. The tolerance of each check is in the script.

## 4. Claim → script → output
| Paper item | Kind | Script (experiments/ unless noted) | Output (results/data/) |
|---|---|---|---|
| Obs. 4.1–4.3, dilute coefficients, orientation threshold | exact | `symbolic/closure_limits.py`, `symbolic/dilute_ranking.py`, `symbolic/jensen_check.py`; values in `src/closures.py` | `symbolic_*.txt` |
| Table 2, Figs. 1–2 (closures, ranking maps) | evaluation of formulas | `make_figures_part1.py` | figures |
| Prop. 3.1, Cor. 3.2 | theorem (formalized in Lean) | — | — |
| 72-case elasticity grid, W2 low-Pr case | numerical | `run_sourcefree_quadrature.py` | `sourcefree_quadrature.json` |
| Quadrature accuracy | numerical | `run_quadrature_refinement.py` | `quadrature_refinement.json` |
| Table 3, Fig. 3 | numerical | `run_pairs_sourcefree.py`, `make_figures_part2.py` | `pairs_sourcefree.json` |
| Props. 5.1, 5.3, 5.7, 5.8, 5.13, Lemma 5.6, Theorem 5.9 | theorems (formalized in Lean; see `docs/claim_map.md`) | — | — |
| Non-uniqueness example, Fig. 4(a) | exact (Kummer) | `run_exact_source_solution.py` | `exact_source_solution.json` |
| Hermite formula vs BVP | exact vs numerical | `run_exact_hermite_check.py` | `exact_hermite_check.json` |
| Prop. 5.3(3) outer-amplitude example; shifted fast mode; start-up (exact, W1); q₁; W2 flow hypotheses | numerical illustration | `run_selection_checks.py` | `selection_checks.json` |
| Remark 5.12 (curved-sheet start-up) | numerical, illustrative | `run_w2_startup.py` | `w2_unsteady.json` |
| Cor. 5.14 formula; fixed-B/fixed-C exact table; W1 map at fixed C | exact + numerical | `run_fixed_source_comparison.py` | `fixed_source_comparison.json` |
| Cor. 5.14 sign condition for S > 0 | **numerical evidence only** | `run_corollary2_grid.py` | `corollary2_grid.json` |
| Fig. 5(b) fixed-B map | numerical | `run_w1_selected_map.py` | `w1_selected.json` |
| Table 4, Fig. 5(c) thresholds and B_c | numerical | `run_w1_reversal_thresholds.py` | `w1_reversal_thresholds.json` |
| Fig. 5(a) exact map | exact formula | `make_figures_part2.py` | figure |
| Theorem 5.9 checks (explicit start-up solution vs Crank–Nicolson, moment identity, limit profile); Prop. 5.13 closed form 6π/Γ(1/4)² and certified μ* enclosures; Prop. 5.3 truncation error D/I(L) | exact + numerical | `run_startup_explicit.py` | `startup_explicit.json` |
| Obs. 6.1 (pressure elimination) | symbolic | `symbolic/eliminate_pressure.py` | `symbolic_eliminate_pressure.txt` |
| Props. 6.3, 6.5 | theorems (formalized in Lean) | — | — |
| Remark 6.4 (truncation non-convergence; printed equation F″(0)) | numerical | `run_farfield_precise.py` | `farfield_precise.json` |
| Free-stream source drift (−0.145 vs −0.140), Fig. 6 | numerical | `run_wellposedness.py`, `run_energy_curved_drift.py`, `make_figures_part1.py` | `wellposedness.json`, `energy_curved_drift.json` |
| Table 5, Fig. 7 (benchmarks) | numerical | `run_bench_flow.py`, `run_bench_truncation.py`, `run_independent_pressure_solver.py` | `bench_flow.txt`, `curved_sheet_truncation.json`, `independent_pressure_solver.json` |
| All quoted numbers | verification | `tests/verify_claims.py` | `results/verification/verify_claims_output.txt` |

## 5. Third-party inputs
The only external inputs are values quoted from the literature and cited in the paper:
- nanoparticle and base-fluid properties (Fe₃O₄, water) as tabulated in Sandeep et al. (2026), in `src/curved_bvp.py`;
- benchmark reference values from Wang (2008) and the compilation of Dawar et al. (2024, Table 2), in `experiments/run_bench_*.py`.

No third-party data files, figures or publication PDFs are included.

## 6. Formal verification (separate repository)
The theorems are formalized in Lean 4 in the companion repository
<https://github.com/bibek-nagpal/nanofluid-formalization-lean>. Nothing in this repository depends on it,
and the Python checks above do not replace it: they reproduce the *numbers*, while the Lean library
certifies the *proofs*. `docs/claim_map.md` maps each result of the paper to its formal status.
