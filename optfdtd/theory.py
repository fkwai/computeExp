"""Pure-NumPy analytical ground truth for Airy diffraction, Fresnel Zone Plate,
and exact Bohren-Huffman Mie scattering (zero SciPy dependency).
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np


# =============================================================================
# 1. Airy Disk (Bessel J1 + Non-paraxial Fraunhofer)
# =============================================================================
def j1_bessel(x: np.ndarray) -> np.ndarray:
    """Bessel function of the first kind J1(x) accurate to <1e-10 in pure NumPy."""
    x_arr = np.asarray(x, dtype=np.float64)
    sign = np.sign(x_arr)
    ax = np.abs(x_arr)
    out = np.zeros_like(ax)

    # Power series for |x| < 12: J1(x) = sum_{k=0}^inf (-1)^k (x/2)^{2k+1} / (k!(k+1)!)
    small = ax < 12.0
    if np.any(small):
        xs = ax[small]
        half = 0.5 * xs
        half2 = half * half
        term = half.copy()
        s = term.copy()
        for k in range(1, 32):
            term *= -half2 / (k * (k + 1))
            s += term
        out[small] = s

    # Hankel asymptotic expansion for |x| >= 12
    large = ~small
    if np.any(large):
        xl = ax[large]
        z = 8.0 * xl
        z2 = z * z
        # P1 and Q1 polynomials for nu = 1 (mu = 4*nu^2 = 4)
        p1 = 1.0 + (4.0 - 1.0) * (4.0 - 9.0) / (2.0 * z2) * (
            -1.0
            + (4.0 - 25.0) * (4.0 - 49.0) / (12.0 * z2)
            * (1.0 - (4.0 - 81.0) * (4.0 - 121.0) / (30.0 * z2))
        )
        q1 = (4.0 - 1.0) / z * (
            1.0
            - (4.0 - 9.0) * (4.0 - 25.0) / (6.0 * z2)
            * (1.0 - (4.0 - 49.0) * (4.0 - 81.0) / (20.0 * z2))
        )
        chi = xl - 0.75 * math.pi
        out[large] = np.sqrt(2.0 / (math.pi * xl)) * (p1 * np.cos(chi) - q1 * np.sin(chi))

    return sign * out


def airy_profile(
    r: np.ndarray, diameter: float, z_prop: float, wavelength: float = 1.0
) -> np.ndarray:
    """Normalized non-paraxial Fraunhofer Airy intensity profile I(r)/I(0)."""
    r_arr = np.asarray(r, dtype=np.float64)
    dist = np.sqrt(r_arr * r_arr + z_prop * z_prop)
    sin_th = r_arr / dist
    cos_th = z_prop / dist
    u = math.pi * diameter * sin_th / wavelength
    pattern = np.ones_like(u)
    nz = np.abs(u) > 1e-12
    pattern[nz] = (2.0 * j1_bessel(u[nz]) / u[nz]) ** 2
    # Obliquity factor cos^2(theta) from Rayleigh-Sommerfeld
    return pattern * (cos_th ** 2)


# =============================================================================
# 2. Fresnel Zone Plate (Non-paraxial Zone Radii & Rayleigh-Sommerfeld Axis)
# =============================================================================
def fzp_zone_radii(f0: float, wavelength0: float, n_zones: int) -> np.ndarray:
    """Exact non-paraxial Fresnel zone radii r_n = sqrt(n*lam*f0 + (n*lam/2)^2)."""
    n = np.arange(1, n_zones + 1, dtype=np.float64)
    return np.sqrt(n * wavelength0 * f0 + (0.5 * n * wavelength0) ** 2)


def fzp_focal_length_chromatic(f0: float, wavelength0: float, wavelength: float) -> float:
    """Expected primary focal length for wavelength != wavelength0: f(lam) ~ f0 * lam0 / lam."""
    return f0 * (wavelength0 / wavelength)


def fzp_axial_intensity_rs(
    z_arr: np.ndarray,
    radii: np.ndarray,
    wavelength: float = 1.0,
    open_even: bool = True,
    n_quad: int = 16,
) -> np.ndarray:
    """On-axis Rayleigh-Sommerfeld intensity |U(0, z)|^2 for a circular FZP."""
    z_a = np.asarray(z_arr, dtype=np.float64)
    k = 2.0 * math.pi / wavelength
    # Zone boundaries: 0, r_1, r_2, ..., r_N
    edges = np.concatenate(([0.0], radii))
    u = np.zeros_like(z_a, dtype=np.complex128)
    # Gauss-Legendre-like midpoint quadrature over each open ring (r_a, r_b)
    for idx in range(len(edges) - 1):
        is_open = (idx % 2 == 0) if open_even else (idx % 2 == 1)
        if not is_open:
            continue
        ra, rb = edges[idx], edges[idx + 1]
        dr = (rb - ra) / n_quad
        rs = ra + (np.arange(n_quad) + 0.5) * dr
        # Rayleigh-Sommerfeld kernel for circular ring: (z / (i*lam*R^2)) * exp(i*k*R) * 2*pi*r*dr
        # (including near-field term (1 - 1/(i*k*R)))
        R = np.sqrt(z_a[:, None] ** 2 + rs[None, :] ** 2)
        phase = np.exp(1j * k * R)
        kernel = (z_a[:, None] / (R * R)) * (1.0 / (1j * wavelength) - 1.0 / (2.0 * math.pi * R)) * phase
        u += np.sum(kernel * (2.0 * math.pi * rs[None, :] * dr), axis=1)
    return np.abs(u) ** 2


# =============================================================================
# 3. Exact Mie Scattering (Bohren-Huffman Algorithm in Pure NumPy)
# =============================================================================
def mie_efficiencies(x: float, n_refr: complex) -> Dict[str, float]:
    """Exact Mie scattering efficiencies Q_sca, Q_ext, Q_back, and asymmetry g.

    Args:
        x: Size parameter 2 * pi * R / lambda_0.
        n_refr: Refractive index of the sphere relative to surrounding medium.
    """
    if x <= 0:
        return {"Q_sca": 0.0, "Q_ext": 0.0, "Q_back": 0.0, "g": 0.0}

    m = complex(n_refr)
    mx = m * x
    n_stop = int(math.floor(x + 4.0 * (x ** (1.0 / 3.0)) + 2.0))
    n_mx = int(math.floor(max(n_stop, abs(mx)) + 15))

    # Downward recurrence for logarithmic derivative D_n(mx)
    D = np.zeros(n_mx + 1, dtype=np.complex128)
    for n in range(n_mx - 1, 0, -1):
        rn = (n + 1) / mx
        D[n] = rn - 1.0 / (D[n + 1] + rn)

    # Upward recurrence for Riccati-Bessel psi_n(x) and chi_n(x)
    psi_prev = math.cos(x)
    psi_curr = math.sin(x)
    chi_prev = -math.sin(x)
    chi_curr = math.cos(x)

    q_ext = 0.0
    q_sca = 0.0
    s_back = 0.0 + 0.0j
    g_sum = 0.0
    an_prev = 0.0 + 0.0j
    bn_prev = 0.0 + 0.0j

    for n in range(1, n_stop + 1):
        fn = (2 * n - 1) / x
        psi_next = fn * psi_curr - psi_prev
        chi_next = fn * chi_curr - chi_prev
        xi_next = complex(psi_next, -chi_next)
        xi_curr = complex(psi_curr, -chi_curr)

        dn = D[n]
        num_a = (dn / m + n / x) * psi_next - psi_curr
        den_a = (dn / m + n / x) * xi_next - xi_curr
        an = num_a / den_a

        num_b = (m * dn + n / x) * psi_next - psi_curr
        den_b = (m * dn + n / x) * xi_next - xi_curr
        bn = num_b / den_b

        q_ext += (2 * n + 1) * (an.real + bn.real)
        q_sca += (2 * n + 1) * (abs(an) ** 2 + abs(bn) ** 2)
        s_back += (2 * n + 1) * ((-1) ** n) * (an - bn)

        if n > 1:
            nm1 = n - 1
            g_sum += (nm1 * (nm1 + 2) / n) * (an_prev * an.conjugate() + bn_prev * bn.conjugate()).real
            g_sum += ((2 * nm1 + 1) / (nm1 * n)) * (an_prev * bn_prev.conjugate()).real

        psi_prev, psi_curr = psi_curr, psi_next
        chi_prev, chi_curr = chi_curr, chi_next
        an_prev, bn_prev = an, bn

    inv_x2 = 2.0 / (x * x)
    q_ext *= inv_x2
    q_sca *= inv_x2
    q_back = (abs(s_back) ** 2) / (x * x)
    g = (4.0 / (x * x * q_sca)) * g_sum if q_sca > 0 else 0.0

    return {
        "Q_sca": float(q_sca),
        "Q_ext": float(q_ext),
        "Q_back": float(q_back),
        "g": float(g),
    }


def mie_qsca_curve(x_arr: np.ndarray, n_refr: float) -> np.ndarray:
    """Evaluate exact Mie Q_sca(x) across an array of size parameters."""
    return np.array([mie_efficiencies(float(x), n_refr)["Q_sca"] for x in x_arr], dtype=np.float64)
