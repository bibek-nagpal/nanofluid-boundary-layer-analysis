"""W2 (curved stretching sheet, kappa=5): unsteady thermal problem started from the unheated state,
  H_t = H'' + (1/R + eps*kappa*F/R) H' + q H - S_add,   H(0,t)=1,  H(L,t)=0 (L large),  H(x,0)=0,
for B = 0 (q = 0) and B > 0. Far-field drift ~ 1/R vanishes, so for q > 0 the spectrum of the far-field
operator reaches up to q > 0: no steady state is approached (growth), whereas B = 0 converges.
Crank-Nicolson on a uniform grid (central differences); prescribed (steady) flow."""
from repo_paths import DATA, FIGURES, VERIFY  # noqa: F401
import json, os, sys, math, numpy as np
from scipy.sparse import diags, identity
from scipy.sparse.linalg import splu

from curved_bvp import Params, solve_collocation, property_ratios
from thermal_tools import FlowExt
OUT = DATA
pr = property_ratios(0.03); KAP = 5.0; LF = 120.0
o, s = solve_collocation(Params(**pr, A6=1.0, kappa=KAP, lam=1.0, S=0.5, Finf=0.0, c_ue=0.0, M=1.0, energy=False), L=LF, tol=1e-10, n0=1500)
flow = FlowExt(s, LF, "stretching")


def run(B, A6=1.15, Pr=6.2, Ra=0.5, Br=0.1, A=0.01, L=600.0, N=6000, dt=0.05, T=200.0):
    D = A6 + Ra; eps = pr['A5'] * Pr / D; q = pr['A1'] * A6 * B / (pr['A2'] * D)
    x = np.linspace(0, L, N + 1); h = x[1] - x[0]; xi = x[1:-1]; R = xi + KAP
    b = 1 / R + eps * KAP * flow.F(xi) / R
    Fp = flow.Fp(xi); Sadd = (pr['A3'] * Br * 1.0 * Fp**2 + pr['A1'] * A6 / pr['A2'] * A * Fp) / D
    Aop = diags([1 / h**2 - b[1:] / (2 * h), -2 / h**2 + q * np.ones(N - 1), 1 / h**2 + b[:-1] / (2 * h)], [-1, 0, 1], format="csc")
    I = identity(N - 1, format="csc"); bc = np.zeros(N - 1); bc[0] = 1 / h**2 - b[0] / (2 * h)
    lu = splu((I - 0.5 * dt * Aop).tocsc()); Bm = I + 0.5 * dt * Aop
    H = np.zeros(N - 1); hist = []
    for n in range(int(round(T / dt))):
        H = lu.solve(Bm @ H + dt * (bc + Sadd))
        if (n + 1) % int(round(10 / dt)) == 0:
            hist.append(dict(t=(n + 1) * dt, Nu=float(-D * (-3 + 4 * H[0] - H[1]) / (2 * h)), maxH=float(np.abs(H).max()),
                             H_at_100=float(np.interp(100.0, xi, H)), H_at_300=float(np.interp(300.0, xi, H))))
    return dict(q=q, history=hist)
