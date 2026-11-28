"""Quick test (about 1 minute): a representative subset of the paper's numbers, recomputed.
Run either with pytest (python -m pytest tests/test_quick.py) or directly (python tests/test_quick.py)."""
import _bootstrap  # noqa: F401
import math
import mpmath as mp
import numpy as np


def test_closures():
    from closures import closure_value, dilute_coeff
    r = 6 / 0.613
    assert abs(dilute_coeff("murshed_sphere", r, 3.0, 0.1) - 5.43) < 5e-3
    assert abs(closure_value("murshed_sph_printed", 0.05, r, 3.0, 0.1) - 1.345) < 5e-4
    assert abs(closure_value("coated_cyl_random", 0.05, r, 3.0, 0.1) - 1.222) < 5e-4
    assert abs(1 / (r + 2) - 0.085) < 5e-4


def test_sensitivity_bound_subset():
    from sourcefree_quadrature import w1_flow, w2_flow, nu_and_elasticity
    f1, L1 = w1_flow(0.03); f2, L2 = w2_flow(0.03)
    for cfg, fl, L in (("W1", f1, L1), ("W2", f2, L2)):
        for A6, Ra, Pr in ((1.05, 0.0, 0.7), (1.8, 2.0, 15.0)):
            e = nu_and_elasticity(cfg, fl, L, A6, Ra, Pr, 0.03)[1]
            assert 0 < e < A6 / (A6 + Ra)
    Nu, E, _ = nu_and_elasticity("W2", f2, L2, 1.8, 2.0, 0.7, 0.03)
    assert abs(Nu - 0.72698) < 2e-5 and abs(E - 0.02419) < 2e-5


def test_exact_solution_and_thresholds():
    from exact_source_solution import Phi, mu_star
    mu, eps, D = 0.69, 1 / 1.65, 1.65
    assert abs(float(D * mp.sqrt(2 * eps) * Phi(mu)) - 0.41579) < 5e-6
    assert abs(float(mu_star(1.0)) - 0.3967) < 1e-4 and abs(float(mu_star(0.7)) - 0.3198) < 1e-4
    assert abs(float(mp.sqrt(2) * Phi(2.5)) - 1.434) < 5e-4 and Phi(1.5) < 0


def test_fixed_C_corollary():
    import verification_tools as T
    fd, fm = T.corollary2_check(0.6, 0.5, 1.0)
    assert abs(fd - fm) < 1e-8


def test_startup_exact():
    import verification_tools as T
    assert abs(T.startup_exact(0.69, 0.6, T=60.0) - float(T.H_fast_exact(1.0, 0.69, 0.6))) < 2e-5
    assert abs(T.q1_exact(0.6) - 1.2) < 1e-6


def test_explicit_startup_theorem():
    import startup_explicit as SE
    cn = SE.crank_nicolson_startup(0.6, 0.6 * 0.69, T=2.0, report=(2.0,))
    ex = SE.H_explicit(2.0, 1.0, 0.69, 0.6)
    assert abs(ex - cn[2.0]) < 3e-6 * ex
    dev = SE.deviation(15.0, 1.0, 1.5, 0.6) * math.exp(1.2 * 15.0)
    assert abs(dev / (SE.kappa(1.5, 0.6) * math.exp(-0.3)) - 1) < 1e-7
    assert abs(float(mp.sqrt(2) * __import__("exact_source_solution").Phi(2.5)) - float(6 * mp.pi / mp.gamma(0.25) ** 2)) < 1e-14


def test_benchmark_truncation():
    from independent_pressure_solver import parent_solve
    s = parent_solve(5.0, L=10.0)
    assert abs(-(s.sol(0)[2] - 0.2) - 1.157631) < 6e-7


if __name__ == "__main__":
    import time
    t0 = time.time()
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            f(); print("PASS", name, flush=True)
    print(f"quick test passed in {time.time() - t0:.0f} s")
