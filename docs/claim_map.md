# Claim map: manuscript numbering, earlier numbering and formal status

The submitted manuscript (`paper/main.tex`, IMA Journal of Applied Mathematics format) numbers results by
section. The Lean formalization (<https://github.com/bibek-nagpal/nanofluid-formalization-lean>) cites the
**earlier** numbering of the October 2026 draft in its docstrings. This table maps one to the other.

Formal status: **F** = formalized as stated in the manuscript (the Lean statement is at least as general);
**F(part)** = formalized in the cases stated in the last column; **—** = not formalized.
Lean names are `File.lean: declaration`, namespace `Nanofluid.*`.

| Manuscript | Earlier draft | Content | Formal | Main Lean declarations / remarks |
|---|---|---|---|---|
| Prop. 3.1 | Prop. 1 | sensitivity bound 0 < ∂ln Nu/∂ln A₆ < A₆/D | F | `SensitivityPaper: Sensitivity.prop1_flat, prop1_curved`. Hypothesis now: F continuous, nondecreasing, non-constant, F(0) ≥ 0 |
| Cor. 3.2 | Cor. 1 | finite shape differences | F | `cor1_flat, cor1_curved` |
| Obs. 4.1–4.3, eq. (4.2) | Obs. 1–3, eq. (4.1) | closure limits, orientation threshold t < 1/(r+2) | F | `Closures: printed_closure_limit, corrected_closure_limit, dilute_h0_eq_maxwell_iff, murshedCylinder_h0_g1, cylCoeff_lt_sphCoeff_iff, threshold_value, coated_counterexample` |
| Hypothesis (D) | — (new) | F continuous, differentiable on (0,∞), F′ → 1, F − ξ − δ = O(ξ⁻¹) | — | the Lean class `Drift`; implied by the earlier |r| + |r′| ≤ Ke^{−cξ} (`Drift.of_exp`) |
| Prop. 5.1(a) | Prop. 2(a) | slow amplitude, slow and fast modes (any real μ); decay under F/ξ → 1, F′ → 1 | F | `SlowMode.slow_limit`, `SelectedGeneral.exists_slow_mode`, `fast_mode`, `FastMode.fast_asymptotics, fast_asymptotics_gauss`, `FlatDecay.prop2a_tendsto`, `KummerBasis.kummer_basis, kummer_slow` |
| Prop. 5.1(b) | Prop. 2(b) | curved stretching sheet envelope (F∞ > 0 dropped) | F | `PropTwoB.prop2b_envelope, prop2b_psi_bound, prop2b_algebraic, prop2b_tendsto` |
| Prop. 5.1(c) | Prop. 2(c) | curved stagnation decay | F | `ModeBounds.prop2c` |
| Prop. 5.1, last sentence | Prop. 2, non-uniqueness | Nu takes every real value | F | `prop2a_family, prop2b_family, prop2c_family` (uses `GlobalODE`) |
| Def. 5.2 | Def. 1 | selected problem | — | definition |
| Prop. 5.3 | Prop. 3 | selected problem; unique truncated solution for large L; C¹ convergence; resonance |H_L′(0)| → ∞; item 3 (outer amplitude 𝒞) under H_f(0) ≠ 0; explicit error D/I(L) for F = ξ | F | `SelectedGeneral.prop3_selected, prop3_truncation, prop3_nusselt, prop3_resonance`; `Truncation.truncation_converges` |
| Rem. 5.4 | Rem. 1 | Levinson, curved geometries (the repeated-root case q = ε²κ²/4 is no longer asserted) | — | not formalized |
| Def. 5.5 | — (new; was "posed in L²_ρ") | start-up solution class, cold start as an L²_ρ trace | — | the Lean class `Uniqueness.StartupClass` |
| Lemma 5.6 | — (new) | uniqueness of the start-up solution, any continuous drift | F | `Uniqueness.halfline_unique, startup_class_unique` |
| Prop. 5.7 | Prop. 4, first sentence | Dirichlet spectrum q₁ < q₂ < ⋯ → ∞, simple, positive ground state, increasing zero counts; eigenvalue ⇔ H_f(0) = 0 | F (ODE form) | `Spectrum.prop4_spectrum`, `StartupSpectral.prop4_eigen`, `GroundStateExistence.exists_groundState`. The operator T (text after Prop. 5.7) is **not** formalized |
| Prop. 5.8(1) | Prop. 4(1) | convergence of the cold start-up for q < q₁ | F(part) | truncated domains, uniformly in L: `StartupEvolution.spectral_gap, prop4_startup`, `GroundStateExistence.prop4_general`. Half-line for a general drift (semigroup argument): **not** formalized |
| Prop. 5.8(2) | Prop. 4(2) | H_sel > 0 for q < q₁ | F | `GroundStateExistence.prop4_general`, `StartupSpectral.prop4_ground` |
| Prop. 5.8(3) | Prop. 4(3) | sign change; growth for q > q₁ | F(part) | sign change and ⟨H_sel, φ₁⟩: `prop4_ground`; growth on [0, L]: `StartupGrowth.pairing_evolution, prop4_growth, tendsto_muL`. Half-line growth for a general drift: **not** formalized |
| Thm 5.9 | — (new) | F = ξ: explicit start-up solution, well-posedness, sharp rate, L²_ρ bounds, limit profile κ_μ ξ e^{−εξ²/2} | F | `StartupExplicit.startup_exists, startup_rate, startup_rate_deriv, startup_L2, startup_L2_lower, startup_asymp, moment_gsel`; `Uniqueness.prop4_S0_wellposed`; `HeatKernel` |
| Rem. 5.10 | paragraph after Prop. 4 | probabilistic representation | — | not formalized; Lemma 5.6 does the identification |
| Rem. 5.11 | Rem. 2 | constant drift | F(part) | q < b²/4: `StartupConstant.constant_exists, constant_rate`. The q > b²/4 clause is **not** formalized |
| Rem. 5.12 | Rem. 3 | curved stretching sheet start-up (W2) | — | operator theory and numerics |
| Prop. 5.13(1) | Prop. 5(1) | exact selected solution, every μ ≥ 0 and S; S = 0 solvable iff μ ∉ {2,4,…}; Nu* = 0 at odd μ (new) | F | `HermiteAll.prop5_selected_all, prop5_S0_all`, `KummerBasis.kummer_slow` |
| Prop. 5.13(2) | Prop. 5(2) | H_sel > 0 for S ≥ 0, 0 ≤ μ < 2; sign of Nu*; q_k = 2kε; Nu* = 6π/Γ(1/4)² ∈ (1.4338, 1.4342) at μ = 5/2 | F | `CriticalValue.prop5_positive`, `ExactSelected.NuStar_pos`, `StartupSpectral.prop4_S0`, `NuNumeric.prop5_example` |
| Prop. 5.13(3) | Prop. 5(3) | reversal threshold μ*, unique for every A₆/D > 0; certified enclosures | F | `ExactThreshold.exists_unique_threshold, reversal_threshold`; `MuStarNumeric.prop5_3_values` |
| Cor. 5.14 | Cor. 2 | fixed dimensional heating coefficient | F for S = 0 | `ExactSelected.NuStar_hasDerivAt_fixedC, fixedC_sign, fixedC_elasticity, Q_zero_pos`. S > 0: numerical evidence only, **not** claimed |
| Obs. 6.1 | Obs. 4 | pressure elimination; printed − derived = 2A₁κFF′/R³ + A₄Gr(H″ + H′/R − H′ − H/R) | F | `PressureElimination.pressure_elimination, printed_sub_derived, printed_inconsistent` |
| Lemma 6.2 | Lemma 1 | asymptotic comparison (c, h₀ continuous, h₀/c differentiable) | F | `AsymptoticComparison.asym_comparison` |
| Prop. 6.3 | Prop. 6 | pressure growth; non-existence for M = 0 (F″ → 0 dropped) | F | `FarField.prop6a`, `PressureNonexistence.prop6b` |
| Rem. 6.4 | Rem. 4 | M > 0 open; truncation numerics | — | open in the paper |
| Prop. 6.5 | Prop. 7 | free-stream sources (any B) | F | `FarField.prop7_flat, prop7_curved` |
| Lemma A.1 | Lemma 2 | growth bound (no continuity of m) | F | `ModeBounds.growth_bound` |
| Tables 2–5, Figs. 1–7, benchmarks | same | computations | — | reproduced by this repository (`tests/verify_claims.py`), not by Lean |

Tables and figures keep their earlier numbers (Table 1 is the status table).

## Changes to formalized statements (for the faithfulness table of the formalization)
The manuscript adopts the weaker hypotheses and stronger conclusions proved in Lean (LEAN_FINDINGS R1–R8).
No statement in the manuscript is stronger than its Lean counterpart, with these deliberate exceptions,
which the manuscript marks as not formalized:
- Prop. 5.8(1),(3) on the half-line for a general drift (semigroup argument under the exponential hypothesis);
- the operator-theoretic paragraph after Prop. 5.7;
- the remark after Prop. 5.13 that, for μ < 0, the Gamma formula is the Nusselt number of the unique decaying solution (the Lean results cover μ ≥ 0; positivity of the closed form for μ < 1 is `NuStar_pos`);
- Rem. 5.11: the explicit substitution for constant drift is stated in words.
