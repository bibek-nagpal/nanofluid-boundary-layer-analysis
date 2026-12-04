"""Exact thermal solution for flat stagnation flow with F = xi + S... (here S = 0, lambda = 1), Gr = Br = A = 0:
      H'' + eps*xi*H' + q*H = 0,   H(0) = 1,   H -> 0,
   eps = A5 Pr / D,  q = A1 A6 B / (A2 D),  D = A6 + Ra,  mu = q/eps = A1 A6 B / (A2 A5 Pr).
Two fundamental solutions (x = eps xi^2 / 2):
   E(xi) = M(mu/2, 1/2, -x),   O(xi) = xi M((mu+1)/2, 3/2, -x)      (Kummer M)
Both decay for mu > 0 (algebraically, ~ x^{-mu/2}, except at the integer mu where a slow coefficient vanishes),
so H(inf)=0 does not select a solution.
Selected solution (additional condition: zero slow-mode amplitude), i.e. cancel the algebraic mode:
   c* = -sqrt(2 eps) Gamma(1 - mu/2) / Gamma((1-mu)/2),   Nu* = -D c* = sqrt(2 A5 Pr D) Phi(mu),
   Phi(mu) = Gamma(1 - mu/2)/Gamma((1-mu)/2).
Elasticity at fixed B: dlnNu/dlnA6 = A6/(2D) - (mu/2)[psi(1-mu/2) - psi((1-mu)/2)]   (A1,A2,A5 fixed).
"""
from repo_paths import DATA, FIGURES, VERIFY  # noqa: F401
import json, numpy as np, mpmath as mp
from scipy.integrate import solve_ivp, solve_bvp
mp.mp.dps = 30


def Phi(mu):
    """Gamma(1 - mu/2) / Gamma((1 - mu)/2), written with the reciprocal Gamma function so that it is
    exactly 0 at odd mu (where Gamma((1 - mu)/2) has a pole); undefined at mu = 2, 4, ... (resonance)."""
    mu = mp.mpf(mu)
    return mp.gamma(1 - mu / 2) * mp.rgamma((1 - mu) / 2)


def nu_selected(mu, A5Pr, D):
    return mp.sqrt(2 * A5Pr * D) * Phi(mu)


def elasticity_exact(mu, A6, D):
    return A6 / (2 * D) - (mu / 2) * (mp.digamma(1 - mu / 2) - mp.digamma((1 - mu) / 2))


def g_fun(mu):  # reversal iff g(mu) > A6/D
    return mu * (mp.digamma(1 - mu / 2) - mp.digamma((1 - mu) / 2))


def mu_star(ratio):
    """Solve g(mu) = A6/D for mu in (0,1)."""
    return mp.findroot(lambda m: g_fun(m) - ratio, (1e-6, 1 - 1e-9), solver='anderson')


def H_family(xi, mu, eps, c):
    x = eps * xi**2 / 2
    return mp.hyp1f1(mu / 2, 0.5, -x) + c * xi * mp.hyp1f1((mu + 1) / 2, 1.5, -x)
