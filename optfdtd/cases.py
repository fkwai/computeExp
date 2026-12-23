"""Three GPU-accelerated 3D Yee-FDTD showcase & verification cases:
  1. airy    : Circular PEC pinhole -> Fraunhofer Airy disk verification
  2. fresnel : Circular PEC Fresnel Zone Plate -> 3D RGB chromatic focusing
  3. mie     : Dielectric microsphere -> Photonic Nanojet + exact Mie Q_sca verification

All cases are parameterized directly by grid resolution (`ppw` or explicit `grid=(nx, ny, nz)`),
time-step Courant number (`sc`), and optional explicit `steps`.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from .solver import FDTDConfig, YeeFDTD3D
from .theory import (
    airy_profile,
    fzp_axial_intensity_rs,
    fzp_focal_length_chromatic,
    fzp_zone_radii,
    mie_efficiencies,
)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _resolve_steps(auto_warmup: int, nt: int, steps: Optional[int]) -> Tuple[int, int, int]:
    """Return (n_warmup, n_dft, n_total) from auto defaults or explicit total steps."""
    if steps is None:
        n_dft = max(nt, 4 * nt)
        return auto_warmup, n_dft, auto_warmup + n_dft
    n_total = max(int(steps), max(8, nt))
    n_dft = min(4 * nt, max(nt, n_total // 4))
    n_warmup = max(0, n_total - n_dft)
    return n_warmup, n_dft, n_total


# =============================================================================
# Case 1: Airy Disk (Circular PEC Aperture)
# =============================================================================
def run_airy(
    ppw: float = 12.0,
    sc: float = 0.5,
    n_pml: int = 10,
    grid: Optional[Tuple[int, int, int]] = None,
    steps: Optional[int] = None,
    d_lam: float = 2.0,
    z_prop_lam: float = 7.0,
    device: str = "cuda:0",
    capture_frames: int = 0,
) -> Dict[str, Any]:
    lxy_lam = 10.0
    lz_lam = z_prop_lam + 2.5

    if grid is not None:
        nx, ny, nz = grid
        # Derive effective ppw so the physical domain fits cleanly inside the requested grid
        ppw_xy = (min(nx, ny) - 2 * n_pml) / lxy_lam
        ppw_z = (nz - 2 * n_pml) / lz_lam
        ppw_val = max(4.0, min(ppw_xy, ppw_z))
    else:
        ppw_val = float(ppw)
        nx = int(round(lxy_lam * ppw_val)) + 2 * n_pml
        ny = nx
        nz = int(round(lz_lam * ppw_val)) + 2 * n_pml

    k0 = n_pml + 4
    k_mask = k0 + max(4, int(round(1.0 * ppw_val)))
    k_det = min(k_mask + int(round(z_prop_lam * ppw_val)), nz - n_pml - 2)
    z_prop_actual = (k_det - k_mask) / ppw_val

    cfg = FDTDConfig(
        nx=nx, ny=ny, nz=nz,
        ppw=ppw_val, sc=sc, n_pml=n_pml,
        device=device,
        tfsf_mode="plane",
        tfsf_bounds=(n_pml, nx - n_pml, n_pml, ny - n_pml, k0, nz - n_pml),
        wavelength=1.0,
    )
    sim = YeeFDTD3D(cfg)

    cx, cy = 0.5 * (nx - 1), 0.5 * (ny - 1)
    ix = torch.arange(nx, device=sim.device, dtype=torch.float32) - cx
    iy = torch.arange(ny, device=sim.device, dtype=torch.float32) - cy
    r_cells = torch.sqrt(ix[:, None] ** 2 + iy[None, :] ** 2)
    open_mask = (r_cells <= 0.5 * d_lam * ppw_val).to(torch.float32)
    sim.set_pec_screen(k_mask, open_mask)

    nt = max(4, int(round(ppw_val / sc)))
    n_warmup, n_dft, n_total = _resolve_steps(int(round(2.4 * (nz / sc))), nt, steps)

    j_mid = ny // 2
    xz_ex = torch.zeros((nx, nz), device=sim.device, dtype=torch.complex64)
    xz_ey = torch.zeros((nx, nz), device=sim.device, dtype=torch.complex64)
    xz_ez = torch.zeros((nx, nz), device=sim.device, dtype=torch.complex64)
    det_ex = torch.zeros((nx, ny), device=sim.device, dtype=torch.complex64)
    det_ey = torch.zeros((nx, ny), device=sim.device, dtype=torch.complex64)
    det_ez = torch.zeros((nx, ny), device=sim.device, dtype=torch.complex64)

    frames: List[np.ndarray] = []
    frame_stride = max(1, n_total // max(1, capture_frames)) if capture_frames > 0 else 0

    _sync(sim.device)
    t0 = time.perf_counter()
    for n in range(n_total):
        sim.step()
        if frame_stride > 0 and (n % frame_stride == 0) and len(frames) < capture_frames:
            frames.append(sim.Ex[:, j_mid, :].detach().cpu().numpy().copy())
        if n >= n_warmup:
            ph = -2.0 * math.pi * (n * sc / ppw_val)
            w = complex(math.cos(ph), math.sin(ph))
            xz_ex += sim.Ex[:, j_mid, :] * w
            xz_ey += sim.Ey[:, j_mid, :] * w
            xz_ez += sim.Ez[:, j_mid, :] * w
            det_ex += sim.Ex[:, :, k_det] * w
            det_ey += sim.Ey[:, :, k_det] * w
            det_ez += sim.Ez[:, :, k_det] * w

    _sync(sim.device)
    elapsed = time.perf_counter() - t0
    vram_gb = sim.vram_gb()

    scale = 1.0 / (n_dft * n_dft)
    xz_I = (xz_ex.abs() ** 2 + xz_ey.abs() ** 2 + xz_ez.abs() ** 2).cpu().numpy() * scale
    det_I = (det_ex.abs() ** 2 + det_ey.abs() ** 2 + det_ez.abs() ** 2).cpu().numpy() * scale
    wave_xz = sim.Ex[:, j_mid, :].detach().cpu().numpy()

    s = slice(n_pml, nx - n_pml)
    r_axis = (np.arange(nx)[s] - cx) / ppw_val
    cut_y = det_I[nx // 2, s]
    cut_x = det_I[s, ny // 2]
    cut_avg = 0.5 * (cut_x + cut_y)
    cut_norm = cut_avg / (float(np.max(cut_avg)) + 1e-30)

    airy_ref = airy_profile(r_axis, d_lam, z_prop_actual, wavelength=1.0)
    roi = np.abs(r_axis) <= min(4.5, 0.45 * ((nx - 2 * n_pml) / ppw_val))
    l2_err = float(np.linalg.norm(cut_norm[roi] - airy_ref[roi]) / (np.linalg.norm(airy_ref[roi]) + 1e-30))
    pos = (r_axis > 0.5) & roi
    r_pos = r_axis[pos]
    r1_fdtd = float(r_pos[np.argmin(cut_norm[pos])])
    r1_airy = float(r_pos[np.argmin(airy_ref[pos])])
    r1_rel_err = abs(r1_fdtd - r1_airy) / (r1_airy + 1e-12)

    cells = nx * ny * nz
    return {
        "case": "airy",
        "device": str(sim.device),
        "grid": [nx, ny, nz],
        "cells": cells,
        "ppw": ppw_val,
        "sc": sc,
        "dt_lam": sc / ppw_val,
        "steps": n_total,
        "elapsed_s": elapsed,
        "throughput_mcells_s": (cells * n_total) / (elapsed * 1e6),
        "vram_gb": vram_gb,
        "metrics": {
            "diameter_lam": d_lam,
            "z_prop_lam": z_prop_actual,
            "fresnel_number": (0.5 * d_lam) ** 2 / z_prop_actual,
            "airy_l2_rel_err": l2_err,
            "first_zero_fdtd_lam": r1_fdtd,
            "first_zero_theory_lam": r1_airy,
            "first_zero_rel_err": r1_rel_err,
        },
        "arrays": {
            "xz_I": xz_I[n_pml : nx - n_pml, n_pml : nz - n_pml],
            "det_I": det_I[n_pml : nx - n_pml, n_pml : ny - n_pml],
            "wave_xz": wave_xz[n_pml : nx - n_pml, n_pml : nz - n_pml],
            "r_axis": r_axis,
            "cut_fdtd": cut_norm,
            "cut_theory": airy_ref,
            "k_mask_rel": k_mask - n_pml,
            "k_det_rel": k_det - n_pml,
            "frames": frames,
        },
    }


# =============================================================================
# Case 2: Fresnel Zone Plate (Single-Wavelength or 3-Wavelength RGB Chromatic)
# =============================================================================
def _run_fresnel_single_lambda(
    wavelength: float,
    ppw: float,
    sc: float,
    n_pml: int,
    grid: Optional[Tuple[int, int, int]],
    steps: Optional[int],
    n_zones: int,
    f0: float,
    device: str,
    capture_frames: int = 0,
) -> Dict[str, Any]:
    radii = fzp_zone_radii(f0, 1.0, n_zones)
    r_max = float(radii[-1])
    lxy_lam = 2.0 * r_max + 2.4
    lz_lam = f0 * 1.8 + 2.0

    if grid is not None:
        nx, ny, nz = grid
        ppw_val = max(4.0, min((min(nx, ny) - 2 * n_pml) / lxy_lam, (nz - 2 * n_pml) / lz_lam))
    else:
        ppw_val = float(ppw)
        nx = int(round(lxy_lam * ppw_val)) + 2 * n_pml
        ny = nx
        nz = int(round(lz_lam * ppw_val)) + 2 * n_pml

    k0 = n_pml + 4
    k_mask = k0 + max(4, int(round(0.8 * ppw_val)))

    cfg = FDTDConfig(
        nx=nx, ny=ny, nz=nz,
        ppw=ppw_val, sc=sc, n_pml=n_pml,
        device=device,
        tfsf_mode="plane",
        tfsf_bounds=(n_pml, nx - n_pml, n_pml, ny - n_pml, k0, nz - n_pml),
        wavelength=wavelength,
    )
    sim = YeeFDTD3D(cfg)

    cx, cy = 0.5 * (nx - 1), 0.5 * (ny - 1)
    ix = (torch.arange(nx, device=sim.device, dtype=torch.float32) - cx) / ppw_val
    iy = (torch.arange(ny, device=sim.device, dtype=torch.float32) - cy) / ppw_val
    r_lam = torch.sqrt(ix[:, None] ** 2 + iy[None, :] ** 2)

    open_mask = torch.zeros((nx, ny), device=sim.device, dtype=torch.float32)
    edges = np.concatenate(([0.0], radii))
    for idx in range(len(edges) - 1):
        if idx % 2 == 0:
            ra, rb = float(edges[idx]), float(edges[idx + 1])
            open_mask[(r_lam >= ra) & (r_lam < rb)] = 1.0
    sim.set_pec_screen(k_mask, open_mask)

    nt = max(4, int(round(ppw_val * wavelength / sc)))
    n_warmup, n_dft, n_total = _resolve_steps(int(round(2.3 * (nz / sc))), nt, steps)

    j_mid = ny // 2
    xz_ex = torch.zeros((nx, nz), device=sim.device, dtype=torch.complex64)
    xz_ey = torch.zeros((nx, nz), device=sim.device, dtype=torch.complex64)
    xz_ez = torch.zeros((nx, nz), device=sim.device, dtype=torch.complex64)

    frames: List[np.ndarray] = []
    frame_stride = max(1, n_total // max(1, capture_frames)) if capture_frames > 0 else 0

    _sync(sim.device)
    t0 = time.perf_counter()
    for n in range(n_total):
        sim.step()
        if frame_stride > 0 and (n % frame_stride == 0) and len(frames) < capture_frames:
            frames.append(sim.Ex[:, j_mid, :].detach().cpu().numpy().copy())
        if n >= n_warmup:
            ph = -2.0 * math.pi * (n * sc / (ppw_val * wavelength))
            w = complex(math.cos(ph), math.sin(ph))
            xz_ex += sim.Ex[:, j_mid, :] * w
            xz_ey += sim.Ey[:, j_mid, :] * w
            xz_ez += sim.Ez[:, j_mid, :] * w

    _sync(sim.device)
    elapsed = time.perf_counter() - t0
    vram_gb = sim.vram_gb()

    scale = 1.0 / (n_dft * n_dft)
    xz_I = (xz_ex.abs() ** 2 + xz_ey.abs() ** 2 + xz_ez.abs() ** 2).cpu().numpy() * scale
    wave_xz = sim.Ex[:, j_mid, :].detach().cpu().numpy()

    z_cells = np.arange(k_mask + 2, nz - n_pml)
    z_after = (z_cells - k_mask) / ppw_val
    axis_I = xz_I[nx // 2, z_cells]
    f_theory = fzp_focal_length_chromatic(f0, 1.0, wavelength)
    win = (z_after >= 0.55 * f_theory) & (z_after <= 1.45 * f_theory)
    f_fdtd = float(z_after[win][np.argmax(axis_I[win])]) if np.any(win) else float(z_after[np.argmax(axis_I)])
    rs_axis = fzp_axial_intensity_rs(z_after, radii, wavelength=wavelength)
    rs_peak_z = float(z_after[win][np.argmax(rs_axis[win])]) if np.any(win) else f_theory

    return {
        "wavelength": wavelength,
        "grid": [nx, ny, nz],
        "cells": nx * ny * nz,
        "steps": n_total,
        "elapsed_s": elapsed,
        "vram_gb": vram_gb,
        "f_theory": f_theory,
        "f_rs_theory": rs_peak_z,
        "f_fdtd": f_fdtd,
        "f_rel_err": abs(f_fdtd - rs_peak_z) / (rs_peak_z + 1e-12),
        "xz_I": xz_I[n_pml : nx - n_pml, n_pml : nz - n_pml],
        "wave_xz": wave_xz[n_pml : nx - n_pml, n_pml : nz - n_pml],
        "z_after": z_after,
        "axis_I": axis_I / (np.max(axis_I[win]) + 1e-30),
        "rs_axis": rs_axis / (np.max(rs_axis[win]) + 1e-30),
        "k_mask_rel": k_mask - n_pml,
        "ppw": ppw_val,
        "radii": radii,
        "frames": frames,
    }


def run_fresnel(
    ppw: float = 12.0,
    sc: float = 0.5,
    n_pml: int = 10,
    grid: Optional[Tuple[int, int, int]] = None,
    steps: Optional[int] = None,
    n_zones: int = 6,
    f0: float = 3.6,
    device: str = "cuda:0",
    rgb: bool = True,
    capture_frames: int = 0,
) -> Dict[str, Any]:
    wavelengths = [1.20, 1.00, 0.82] if rgb else [1.00]
    sub_results = []
    for lam in wavelengths:
        cf = capture_frames if (lam == 1.00 or len(wavelengths) == 1) else 0
        sub_results.append(
            _run_fresnel_single_lambda(
                wavelength=lam, ppw=ppw, sc=sc, n_pml=n_pml,
                grid=grid, steps=steps, n_zones=n_zones, f0=f0,
                device=device, capture_frames=cf,
            )
        )

    total_elapsed = sum(r["elapsed_s"] for r in sub_results)
    total_steps = sum(r["steps"] for r in sub_results)
    cells = sub_results[0]["cells"]
    max_vram = max(r["vram_gb"] for r in sub_results)
    g_res = sub_results[1] if len(sub_results) == 3 else sub_results[0]
    f_errs = [r["f_rel_err"] for r in sub_results]

    return {
        "case": "fresnel",
        "device": device if torch.cuda.is_available() else "cpu",
        "grid": g_res["grid"],
        "cells": cells,
        "ppw": g_res["ppw"],
        "sc": sc,
        "dt_lam": sc / g_res["ppw"],
        "steps": total_steps,
        "elapsed_s": total_elapsed,
        "throughput_mcells_s": (cells * total_steps) / (total_elapsed * 1e6),
        "vram_gb": max_vram,
        "rgb": rgb,
        "metrics": {
            "n_zones": n_zones,
            "wavelengths": wavelengths,
            "f_fdtd_lam": [r["f_fdtd"] for r in sub_results],
            "f_theory_rs_lam": [r["f_rs_theory"] for r in sub_results],
            "f_rel_err_per_lam": f_errs,
            "mean_focal_rel_err": float(np.mean(f_errs)),
        },
        "arrays": {
            "rgb_xz_I": [r["xz_I"] for r in sub_results],
            "wave_xz": g_res["wave_xz"],
            "z_after": g_res["z_after"],
            "axis_fdtd": g_res["axis_I"],
            "axis_theory": g_res["rs_axis"],
            "k_mask_rel": g_res["k_mask_rel"],
            "frames": g_res["frames"],
        },
    }


# =============================================================================
# Case 3: Mie Scattering & Photonic Nanojet (Dielectric Microsphere)
# =============================================================================
def run_mie(
    ppw: float = 12.0,
    sc: float = 0.5,
    n_pml: int = 10,
    grid: Optional[Tuple[int, int, int]] = None,
    steps: Optional[int] = None,
    radius_lam: float = 1.5,
    n_refr: float = 1.60,
    wavelength: float = 1.0,
    device: str = "cuda:0",
    capture_frames: int = 0,
) -> Dict[str, Any]:
    sf_gap = 6
    if grid is not None:
        nx, ny, nz = grid
        tf_xy_avail = min(nx, ny) - 2 * (n_pml + sf_gap) - 4
        tf_z_avail = nz - 2 * (n_pml + sf_gap) - 4
        # Physical span: xy = 2*R + 2.0 lam, z = 2*R + 0.9 + max(2.6, 1.4*R) lam
        span_xy_lam = 2.0 * radius_lam + 2.0
        span_z_lam = 2.0 * radius_lam + 0.9 + max(2.6, 1.4 * radius_lam)
        ppw_val = max(4.0, min(tf_xy_avail / span_xy_lam, tf_z_avail / span_z_lam))
        r_cells = radius_lam * ppw_val
        tf_pad_z_front = int(round(0.9 * ppw_val)) + 2
    else:
        ppw_val = float(ppw)
        tf_pad_xy = int(round(1.0 * ppw_val)) + 2
        tf_pad_z_front = int(round(0.9 * ppw_val)) + 2
        tf_pad_z_back = int(round(max(2.6, 1.4 * radius_lam) * ppw_val)) + 2
        r_cells = radius_lam * ppw_val
        d_cells = int(round(2.0 * r_cells))
        nx = d_cells + 2 * tf_pad_xy + 2 * (n_pml + sf_gap)
        ny = nx
        nz = d_cells + tf_pad_z_front + tf_pad_z_back + 2 * (n_pml + sf_gap)

    i0, i1 = n_pml + sf_gap, nx - n_pml - sf_gap
    j0, j1 = n_pml + sf_gap, ny - n_pml - sf_gap
    k0, k1 = n_pml + sf_gap, nz - n_pml - sf_gap

    cx = 0.5 * (nx - 1)
    cy = 0.5 * (ny - 1)
    cz = k0 + tf_pad_z_front + r_cells

    cfg = FDTDConfig(
        nx=nx, ny=ny, nz=nz,
        ppw=ppw_val, sc=sc, n_pml=n_pml,
        device=device,
        tfsf_mode="box",
        tfsf_bounds=(i0, i1, j0, j1, k0, k1),
        wavelength=wavelength,
    )
    sim = YeeFDTD3D(cfg)
    sim.set_dielectric_sphere(cx, cy, cz, r_cells, n_refr=n_refr, subcell_n=2)

    nt = max(4, int(round(ppw_val * wavelength / sc)))
    auto_warmup = int(round((2.6 * nz + 3.0 * n_refr * (2.0 * r_cells)) / sc))
    n_warmup, n_dft, n_total = _resolve_steps(auto_warmup, nt, steps)

    j_mid = ny // 2
    mi0, mi1 = i0 - 2, i1 + 2
    mj0, mj1 = j0 - 2, j1 + 2
    mk0, mk1 = k0 - 2, k1 + 2

    xz_ex = torch.zeros((nx, nz), device=sim.device, dtype=torch.complex64)
    xz_ey = torch.zeros((nx, nz), device=sim.device, dtype=torch.complex64)
    xz_ez = torch.zeros((nx, nz), device=sim.device, dtype=torch.complex64)

    def c2(a: int, b: int) -> torch.Tensor:
        return torch.zeros((a, b), device=sim.device, dtype=torch.complex64)

    sx_len, sy_len, sz_len = mi1 - mi0, mj1 - mj0, mk1 - mk0
    z0_ex, z0_ey, z0_hx, z0_hy = c2(sx_len, sy_len), c2(sx_len, sy_len), c2(sx_len, sy_len), c2(sx_len, sy_len)
    z1_ex, z1_ey, z1_hx, z1_hy = c2(sx_len, sy_len), c2(sx_len, sy_len), c2(sx_len, sy_len), c2(sx_len, sy_len)
    x0_ey, x0_ez, x0_hy, x0_hz = c2(sy_len, sz_len), c2(sy_len, sz_len), c2(sy_len, sz_len), c2(sy_len, sz_len)
    x1_ey, x1_ez, x1_hy, x1_hz = c2(sy_len, sz_len), c2(sy_len, sz_len), c2(sy_len, sz_len), c2(sy_len, sz_len)
    y0_ez, y0_ex, y0_hz, y0_hx = c2(sx_len, sz_len), c2(sx_len, sz_len), c2(sx_len, sz_len), c2(sx_len, sz_len)
    y1_ez, y1_ex, y1_hz, y1_hx = c2(sx_len, sz_len), c2(sx_len, sz_len), c2(sx_len, sz_len), c2(sx_len, sz_len)

    inc_ex_dft = 0.0 + 0.0j
    inc_hy_dft = 0.0 + 0.0j
    k1d_ref = (k0 + sim._k1d_off) + 2

    frames: List[np.ndarray] = []
    frame_stride = max(1, n_total // max(1, capture_frames)) if capture_frames > 0 else 0

    _sync(sim.device)
    t0 = time.perf_counter()
    for n in range(n_total):
        sim.step()
        if frame_stride > 0 and (n % frame_stride == 0) and len(frames) < capture_frames:
            frames.append(sim.Ex[:, j_mid, :].detach().cpu().numpy().copy())
        if n >= n_warmup:
            ph_e = -2.0 * math.pi * ((n + 1.0) * sc / (ppw_val * wavelength))
            ph_h = -2.0 * math.pi * ((n + 0.5) * sc / (ppw_val * wavelength))
            we = complex(math.cos(ph_e), math.sin(ph_e))
            wh = complex(math.cos(ph_h), math.sin(ph_h))

            xz_ex += sim.Ex[:, j_mid, :] * we
            xz_ey += sim.Ey[:, j_mid, :] * we
            xz_ez += sim.Ez[:, j_mid, :] * we

            inc_ex_dft += float(sim.aux1d.ex[k1d_ref]) * we
            inc_hy_dft += 0.5 * float(sim.aux1d.hy[k1d_ref] + sim.aux1d.hy[k1d_ref - 1]) * wh

            sx, sy, sz = slice(mi0, mi1), slice(mj0, mj1), slice(mk0, mk1)
            z0_ex += sim.Ex[sx, sy, mk0] * we
            z0_ey += sim.Ey[sx, sy, mk0] * we
            z0_hx += 0.5 * (sim.Hx[sx, sy, mk0] + sim.Hx[sx, sy, mk0 - 1]) * wh
            z0_hy += 0.5 * (sim.Hy[sx, sy, mk0] + sim.Hy[sx, sy, mk0 - 1]) * wh

            z1_ex += sim.Ex[sx, sy, mk1] * we
            z1_ey += sim.Ey[sx, sy, mk1] * we
            z1_hx += 0.5 * (sim.Hx[sx, sy, mk1] + sim.Hx[sx, sy, mk1 - 1]) * wh
            z1_hy += 0.5 * (sim.Hy[sx, sy, mk1] + sim.Hy[sx, sy, mk1 - 1]) * wh

            x0_ey += sim.Ey[mi0, sy, sz] * we
            x0_ez += sim.Ez[mi0, sy, sz] * we
            x0_hy += 0.5 * (sim.Hy[mi0, sy, sz] + sim.Hy[mi0 - 1, sy, sz]) * wh
            x0_hz += 0.5 * (sim.Hz[mi0, sy, sz] + sim.Hz[mi0 - 1, sy, sz]) * wh

            x1_ey += sim.Ey[mi1, sy, sz] * we
            x1_ez += sim.Ez[mi1, sy, sz] * we
            x1_hy += 0.5 * (sim.Hy[mi1, sy, sz] + sim.Hy[mi1 - 1, sy, sz]) * wh
            x1_hz += 0.5 * (sim.Hz[mi1, sy, sz] + sim.Hz[mi1 - 1, sy, sz]) * wh

            y0_ez += sim.Ez[sx, mj0, sz] * we
            y0_ex += sim.Ex[sx, mj0, sz] * we
            y0_hz += 0.5 * (sim.Hz[sx, mj0, sz] + sim.Hz[sx, mj0 - 1, sz]) * wh
            y0_hx += 0.5 * (sim.Hx[sx, mj0, sz] + sim.Hx[sx, mj0 - 1, sz]) * wh

            y1_ez += sim.Ez[sx, mj1, sz] * we
            y1_ex += sim.Ex[sx, mj1, sz] * we
            y1_hz += 0.5 * (sim.Hz[sx, mj1, sz] + sim.Hz[sx, mj1 - 1, sz]) * wh
            y1_hx += 0.5 * (sim.Hx[sx, mj1, sz] + sim.Hx[sx, mj1 - 1, sz]) * wh

    _sync(sim.device)
    elapsed = time.perf_counter() - t0
    vram_gb = sim.vram_gb()

    def flux(ea, hb, eb, ha) -> float:
        return float(0.5 * torch.real(ea * hb.conj() - eb * ha.conj()).sum().item())

    p_sca = (
        +flux(z1_ex, z1_hy, z1_ey, z1_hx)
        -flux(z0_ex, z0_hy, z0_ey, z0_hx)
        +flux(x1_ey, x1_hz, x1_ez, x1_hy)
        -flux(x0_ey, x0_hz, x0_ez, x0_hy)
        +flux(y1_ez, y1_hx, y1_ex, y1_hz)
        -flux(y0_ez, y0_hx, y0_ex, y0_hz)
    )
    i_inc = 0.5 * (inc_ex_dft * inc_hy_dft.conjugate()).real
    q_sca_fdtd = p_sca / (i_inc * math.pi * r_cells * r_cells + 1e-30)

    x_param = 2.0 * math.pi * radius_lam / wavelength
    mie_ref = mie_efficiencies(x_param, n_refr)
    q_sca_theory = mie_ref["Q_sca"]
    q_sca_rel_err = abs(q_sca_fdtd - q_sca_theory) / (q_sca_theory + 1e-30)

    inc_e2 = float(abs(inc_ex_dft) ** 2) + 1e-30
    xz_I = (xz_ex.abs() ** 2 + xz_ey.abs() ** 2 + xz_ez.abs() ** 2).cpu().numpy() / inc_e2
    wave_xz = sim.Ex[:, j_mid, :].detach().cpu().numpy()

    k_back = int(math.ceil(cz + r_cells))
    z_jet_cells = np.arange(k_back, k1)
    jet_profile = xz_I[nx // 2, z_jet_cells]
    jet_peak_idx = int(np.argmax(jet_profile))
    jet_peak_enh = float(jet_profile[jet_peak_idx])
    jet_peak_z_lam = (z_jet_cells[jet_peak_idx] - cz) / ppw_val

    k_peak = int(z_jet_cells[jet_peak_idx])
    trans = xz_I[i0:i1, k_peak]
    half_max = 0.5 * float(np.max(trans))
    above = np.where(trans >= half_max)[0]
    jet_fwhm_lam = (float(above[-1] - above[0] + 1) / ppw_val) if len(above) > 1 else 0.0

    cells = nx * ny * nz
    return {
        "case": "mie",
        "device": str(sim.device),
        "grid": [nx, ny, nz],
        "cells": cells,
        "ppw": ppw_val,
        "sc": sc,
        "dt_lam": sc / ppw_val,
        "steps": n_total,
        "elapsed_s": elapsed,
        "throughput_mcells_s": (cells * n_total) / (elapsed * 1e6),
        "vram_gb": vram_gb,
        "metrics": {
            "radius_lam": radius_lam,
            "wavelength": wavelength,
            "n_refr": n_refr,
            "size_parameter_x": x_param,
            "Q_sca_fdtd": q_sca_fdtd,
            "Q_sca_theory": q_sca_theory,
            "Q_sca_rel_err": q_sca_rel_err,
            "nanojet_peak_enhancement": jet_peak_enh,
            "nanojet_peak_z_from_center_lam": jet_peak_z_lam,
            "nanojet_fwhm_lam": jet_fwhm_lam,
        },
        "arrays": {
            "xz_I": xz_I[i0:i1, k0:k1],
            "wave_xz": wave_xz[i0:i1, k0:k1],
            "sphere_cx_rel": cx - i0,
            "sphere_cz_rel": cz - k0,
            "sphere_r_cells": r_cells,
            "axis_z_lam": (np.arange(k0, k1) - cz) / ppw_val,
            "axis_I": xz_I[nx // 2, k0:k1],
            "frames": frames,
        },
    }
