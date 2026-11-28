"""Effective thermal-conductivity closures k_nf/k_f used or implied in the shape comparison.

Notation: r = k_p/k_f, g = k_l/k_f (layer), a = particle radius, h = layer thickness,
          alpha = 1 + h/(2a), beta = 1 + h/a  (Sandeep et al. (2026) uses d for the particle size;
          we take d = a, the radius, as in the Leong/Murshed model).
All functions return k_nf/k_f.
"""
from repo_paths import DATA, FIGURES, VERIFY  # noqa: F401
import numpy as np


# ---- Sandeep et al. (2026) / Leong-Murshed family (as reproduced in Sandeep et al. (2026) Eqs. 1-2 and Dawar et al. 2024 Eq. 7)
def murshed_sphere(phi, r, g, alpha, beta, den_pow=3):
    """den_pow=3: corrected; den_pow=2: as printed in Sandeep et al. (2026) Eq. (1)."""
    num = g * phi * (r - g) * (2 * alpha**3 - beta**3 + 1) + ((g - 1) * phi * beta**3 + 1) * alpha**3 * (r + 2 * g)
    den = alpha**den_pow * (r + 2 * g) - (alpha**3 + beta**3 - 1) * (r - g) * phi
    return num / den


def murshed_cylinder(phi, r, g, alpha, beta):
    """Sandeep et al. (2026) Eq. (2): two-dimensional model (heat flow normal to parallel cylinder axes)."""
    num = phi * (r - g) * g * (alpha**2 - beta**2 + 1) + (r + g) * alpha**2 * (phi * beta**2 * (g - 1) + 1)
    den = (r + g) * alpha**2 - (r - g) * phi * (alpha**2 + beta**2 - 1)
    return num / den


# ---- classical references
def maxwell(phi, r):
    return (r + 2 + 2 * phi * (r - 1)) / (r + 2 - phi * (r - 1))


def hamilton_crosser(phi, r, n):
    """n = 3 (spheres, = Maxwell), n = 6 (cylinders, sphericity 0.5). HC: shape factor intended for r > ~100."""
    return (r + (n - 1) - (n - 1) * phi * (1 - r)) / (r + (n - 1) + phi * (1 - r))


def rayleigh_2d(phi, r):
    """Aligned cylinders, conduction transverse to the axes (2-D Maxwell/Rayleigh)."""
    return (r + 1 + phi * (r - 1)) / (r + 1 - phi * (r - 1))


# ---- internally consistent core-shell (coated-particle) Maxwell-type models
def coated_sphere_equiv(r, g, beta):
    """Equivalent conductivity (/k_f) of a sphere (k_p) coated by a shell (k_l), outer/inner radius = beta.
    Exact single-inclusion result (e.g. Yu & Choi 2003 form)."""
    c = 1 / beta**3
    return g * ((r + 2 * g) + 2 * c * (r - g)) / ((r + 2 * g) - c * (r - g))


def coated_cyl_equiv_transverse(r, g, beta):
    c = 1 / beta**2
    return g * ((r + g) + c * (r - g)) / ((r + g) - c * (r - g))


def coated_cyl_equiv_axial(r, g, beta):
    c = 1 / beta**2
    return c * r + (1 - c) * g


def maxwell_coated_sphere(phi, r, g, beta):
    """Maxwell with the complex particle (volume fraction phi*beta^3). Reduces to Maxwell when beta=1 or g=r."""
    ke = coated_sphere_equiv(r, g, beta); pc = phi * beta**3
    return (ke + 2 + 2 * pc * (ke - 1)) / (ke + 2 - pc * (ke - 1))


def dilute_coeff(model, r, g=1.0, h_over_a=0.0):
    """Exact first-order coefficient C in k_nf/k_f = 1 + C*phi + O(phi^2)."""
    beta = 1 + h_over_a; alpha = 1 + h_over_a / 2
    if model == "murshed_sphere":
        return beta**3 * (g - 1) + (r - g) * (g * (2 * alpha**3 - beta**3 + 1) + alpha**3 + beta**3 - 1) / (alpha**3 * (r + 2 * g))
    if model == "murshed_cylinder":
        return beta**2 * (g - 1) + (r - g) * (g * (alpha**2 - beta**2 + 1) + alpha**2 + beta**2 - 1) / (alpha**2 * (r + g))
    if model == "maxwell":
        return 3 * (r - 1) / (r + 2)
    if model == "hc6":
        return 6 * (r - 1) / (r + 5)
    if model == "rayleigh2d":
        return 2 * (r - 1) / (r + 1)
    if model == "random_cyl":          # isotropic average of long cylinders: (axial + 2 transverse)/3
        return (r - 1) / 3 + 4 * (r - 1) / (3 * (r + 1))
    if model == "coated_sphere":
        ke = coated_sphere_equiv(r, g, beta); return 3 * beta**3 * (ke - 1) / (ke + 2)
    if model == "coated_cyl_transverse":
        ke = coated_cyl_equiv_transverse(r, g, beta); return 2 * beta**2 * (ke - 1) / (ke + 1)
    if model == "coated_cyl_random":
        kt = coated_cyl_equiv_transverse(r, g, beta); ka = coated_cyl_equiv_axial(r, g, beta)
        return beta**2 * ((ka - 1) + 4 * (kt - 1) / (kt + 1)) / 3
    raise ValueError(model)


def nan_random_cylinders(phi, ka, kt):
    """Randomly oriented long cylinders (isotropic), Maxwell-Garnett-type form of Nan et al. (1997)
    without interfacial resistance, depolarisation factors L11 = 1/2 (transverse), L33 = 0 (axial).
    ka, kt: axial and transverse conductivities of the (possibly coated) cylinder, /k_f.
    phi: volume fraction of the (complex) cylinders."""
    L11, L33 = 0.5, 0.0
    b11 = (kt - 1) / (1 + L11 * (kt - 1)); b33 = (ka - 1) / (1 + L33 * (ka - 1))
    return (3 + phi * (2 * b11 * (1 - L11) + b33 * (1 - L33))) / (3 - phi * (2 * b11 * L11 + b33 * L33))


def coated_random_cylinders(phi, r, g, beta):
    ka = coated_cyl_equiv_axial(r, g, beta); kt = coated_cyl_equiv_transverse(r, g, beta)
    return nan_random_cylinders(phi * beta**2, ka, kt)


def coated_transverse_cylinders(phi, r, g, beta):
    kt = coated_cyl_equiv_transverse(r, g, beta); pc = phi * beta**2
    return (kt + 1 + pc * (kt - 1)) / (kt + 1 - pc * (kt - 1))


def closure_value(name, phi, r, g=3.0, h_over_a=0.1):
    beta = 1 + h_over_a; alpha = 1 + h_over_a / 2
    return {
        "murshed_sph_printed": lambda: murshed_sphere(phi, r, g, alpha, beta, 2),
        "murshed_sph": lambda: murshed_sphere(phi, r, g, alpha, beta, 3),
        "murshed_cyl": lambda: murshed_cylinder(phi, r, g, alpha, beta),
        "maxwell": lambda: maxwell(phi, r),
        "hc6": lambda: hamilton_crosser(phi, r, 6),
        "rayleigh2d": lambda: rayleigh_2d(phi, r),
        "random_cyl": lambda: nan_random_cylinders(phi, r, r),
        "coated_sph": lambda: maxwell_coated_sphere(phi, r, g, beta),
        "coated_cyl_transverse": lambda: coated_transverse_cylinders(phi, r, g, beta),
        "coated_cyl_random": lambda: coated_random_cylinders(phi, r, g, beta),
    }[name]()
