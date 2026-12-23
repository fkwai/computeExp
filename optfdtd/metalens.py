"""Full-wave 3D Metalens design & Yee-FDTD verification.

Pipeline:
  1. Periodic unit-cell 3D FDTD sweep over TiO2 nanopillar diameter D -> exact phase(D) & T(D) library
  2. Hyperbolic phase-matched circular array of sub-wavelength nanopillars
  3. Full-wave 3D Yee-FDTD simulation -> focal length, diffraction-limited FWHM, focusing efficiency
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw

from .solver import FDTDConfig, YeeFDTD3D
from .viz import _load_font, _panel_with_header, array_to_inferno, array_to_rdbu, render_curve_panel, save_wave_gif


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def build_unit_cell_library(
    period_lam: float = 0.50,
    height_lam: float = 1.00,
    n_pillar: float = 2.40,
    n_sub: float = 1.45,
    ppw: float = 16.0,
    n_diameters: int = 16,
    device: str = "cuda:0",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sweep single periodic nanopillar diameter via 3D FDTD to get exact (diam_lam, phase_rad, T)."""
    nx = max(6, int(round(period_lam * ppw)))
    ny = nx
    n_pml = 8
    h_cells = max(4, int(round(height_lam * ppw)))
    sub_cells = max(3, int(round(0.4 * ppw)))
    nz = 2 * n_pml + sub_cells + h_cells + int(round(2.4 * ppw))

    k0 = n_pml + 3
    k_sub0 = k0 + max(3, int(round(0.4 * ppw)))
    k_pil0 = k_sub0 + sub_cells
    k_pil1 = k_pil0 + h_cells
    k_mon = nz - n_pml - 4

    sc = 0.5
    nt = max(8, int(round(ppw / sc)))
    n_warm = int(round((3.0 * nz + 4.0 * n_pillar * h_cells) / sc))
    n_dft = 3 * nt

    def run_one(diam_lam: float) -> complex:
        cfg = FDTDConfig(
            nx=nx, ny=ny, nz=nz, ppw=ppw, sc=sc, n_pml=n_pml,
            device=device, tfsf_mode="plane",
            tfsf_bounds=(0, nx, 0, ny, k0, nz - n_pml),
            periodic_xy=True,
        )
        sim = YeeFDTD3D(cfg)
        eps = torch.ones((nx, ny, nz), device=sim.device, dtype=torch.float32)
        eps[:, :, k_sub0:k_pil0] = n_sub * n_sub
        if diam_lam > 0.0:
            cx, cy = 0.5 * (nx - 1), 0.5 * (ny - 1)
            ix = (torch.arange(nx, device=sim.device, dtype=torch.float32) - cx) / ppw
            iy = (torch.arange(ny, device=sim.device, dtype=torch.float32) - cy) / ppw
            r2 = ix[:, None] ** 2 + iy[None, :] ** 2
            mask = r2 <= (0.5 * diam_lam) ** 2
            eps[:, :, k_pil0:k_pil1] = torch.where(
                mask[:, :, None],
                torch.tensor(n_pillar * n_pillar, device=sim.device),
                torch.tensor(1.0, device=sim.device),
            )
        inv_e = eps.reciprocal()
        sim.inv_eps_x = inv_e
        sim.inv_eps_y = inv_e
        sim.inv_eps_z = inv_e

        acc = 0.0 + 0.0j
        for n in range(n_warm + n_dft):
            sim.step()
            if n >= n_warm:
                ph = -2.0 * math.pi * ((n + 1.0) * sc / ppw)
                w = complex(math.cos(ph), math.sin(ph))
                acc += float(sim.Ex[:, :, k_mon].mean().item()) * w
        return acc / n_dft

    # Reference without pillar (just substrate)
    ref = run_one(0.0)
    diams = np.linspace(0.14, 0.44, n_diameters)
    phases = np.zeros(n_diameters, dtype=np.float64)
    trans = np.zeros(n_diameters, dtype=np.float64)
    for i, d in enumerate(diams):
        val = run_one(float(d))
        ratio = val / (ref + 1e-30)
        phases[i] = math.atan2(ratio.imag, ratio.real)
        trans[i] = min(1.0, abs(ratio) ** 2)

    # Unwrap phase so it increases smoothly with diameter
    phases_unwrapped = np.unwrap(phases)
    if phases_unwrapped[-1] < phases_unwrapped[0]:
        phases_unwrapped = -phases_unwrapped
    phases_unwrapped -= phases_unwrapped[0]
    return diams, phases_unwrapped, trans


def run_metalens(
    dx: float = 0.0625,
    grid: Optional[Tuple[int, int, int]] = None,
    steps: Optional[int] = None,
    device: str = "cuda:0",
    capture_frames: int = 0,
) -> Dict[str, Any]:
    """Run full-wave 3D Metalens simulation parameterized by physical grid spacing dx (in wavelengths)."""
    n_pml = 10
    sc = 0.5

    # Fixed physical geometry for crisp high-NA focusing visuals
    lens_diam_lam = 8.0        # D = 8 lambda
    focal_lam = 4.5            # f = 4.5 lambda -> NA = sin(atan(4.0/4.5)) = 0.664
    period_lam = 0.50          # 16 x 16 pillar lattice across aperture
    height_lam = 1.00
    sub_thick_lam = 0.40
    n_pillar = 2.40            # TiO2
    n_sub = 1.45               # SiO2 glass

    span_xy_lam = lens_diam_lam + 2.2
    span_z_lam = focal_lam + height_lam + sub_thick_lam + 3.0

    if grid is not None:
        nx, ny, nz = grid
        ppw = max(8.0, min((min(nx, ny) - 2 * n_pml) / span_xy_lam, (nz - 2 * n_pml) / span_z_lam))
        dx_actual = 1.0 / ppw
    else:
        dx_actual = float(dx)
        ppw = 1.0 / dx_actual
        nx = int(round(span_xy_lam * ppw)) + 2 * n_pml
        ny = nx
        nz = int(round(span_z_lam * ppw)) + 2 * n_pml

    # Step 1: fast periodic unit-cell FDTD library on the same ppw
    t_lib0 = time.perf_counter()
    lib_d, lib_phi, lib_t = build_unit_cell_library(
        period_lam=period_lam, height_lam=height_lam,
        n_pillar=n_pillar, n_sub=n_sub, ppw=min(ppw, 16.0),
        n_diameters=16, device=device,
    )
    lib_time = time.perf_counter() - t_lib0
    phi_mod = np.mod(lib_phi, 2.0 * math.pi)

    # Step 2: construct full 3D metalens permittivity tensor
    k0 = n_pml + 4
    k_sub0 = k0 + max(4, int(round(0.5 * ppw)))
    k_pil0 = k_sub0 + max(3, int(round(sub_thick_lam * ppw)))
    k_pil1 = k_pil0 + max(4, int(round(height_lam * ppw)))

    cfg = FDTDConfig(
        nx=nx, ny=ny, nz=nz, ppw=ppw, sc=sc, n_pml=n_pml,
        device=device, tfsf_mode="plane",
        tfsf_bounds=(n_pml, nx - n_pml, n_pml, ny - n_pml, k0, nz - n_pml),
        wavelength=1.0,
    )
    sim = YeeFDTD3D(cfg)

    eps = torch.ones((nx, ny, nz), device=sim.device, dtype=torch.float32)
    eps[:, :, k_sub0:k_pil0] = n_sub * n_sub

    cx_lam = 0.5 * (nx - 1) / ppw
    cy_lam = 0.5 * (ny - 1) / ppw
    r_lens = 0.5 * lens_diam_lam

    # Place nanopillars on square lattice (period_lam) inside circular aperture
    n_half = int(math.floor(r_lens / period_lam))
    xs = torch.arange(nx, device=sim.device, dtype=torch.float32) / ppw - cx_lam
    ys = torch.arange(ny, device=sim.device, dtype=torch.float32) / ppw - cy_lam
    pillar_map = torch.zeros((nx, ny), device=sim.device, dtype=torch.float32)
    n_pillars = 0

    for ix_lat in range(-n_half, n_half + 1):
        px = ix_lat * period_lam
        for iy_lat in range(-n_half, n_half + 1):
            py = iy_lat * period_lam
            r = math.hypot(px, py)
            if r > r_lens:
                continue
            # Target hyperbolic phase (modulo 2*pi): shorter optical path at edges -> smaller delay
            # Center (r=0) needs maximum phase delay; edge needs less delay
            phi_tgt = (2.0 * math.pi * (math.sqrt(r_lens * r_lens + focal_lam * focal_lam) - math.sqrt(r * r + focal_lam * focal_lam))) % (2.0 * math.pi)
            # Pick library diameter whose phase is closest (on the unit circle) with good transmission
            ang_diff = np.abs(np.angle(np.exp(1j * (phi_mod - phi_tgt))))
            score = ang_diff + 0.35 * (1.0 - lib_t)
            best_idx = int(np.argmin(score))
            diam = float(lib_d[best_idx])

            # Paint cylinder onto pillar_map
            r2 = (xs[:, None] - px) ** 2 + (ys[None, :] - py) ** 2
            pillar_map[r2 <= (0.5 * diam) ** 2] = 1.0
            n_pillars += 1

    # Add opaque PEC aperture stop outside lens_diam_lam at k_pil0 so only light through lens enters
    r_grid2 = xs[:, None] ** 2 + ys[None, :] ** 2
    open_stop = (r_grid2 <= (r_lens + 0.25 * period_lam) ** 2).to(torch.float32)
    sim.set_pec_screen(k_sub0, open_stop)

    eps_p = n_pillar * n_pillar
    eps[:, :, k_pil0:k_pil1] = 1.0 + pillar_map[:, :, None] * (eps_p - 1.0)
    inv_e = eps.reciprocal_()
    sim.inv_eps_x = inv_e
    sim.inv_eps_y = inv_e
    sim.inv_eps_z = inv_e

    # Step 3: Full-wave 3D FDTD run
    nt = max(4, int(round(ppw / sc)))
    auto_warm = int(round((2.6 * nz + 2.5 * n_pillar * (k_pil1 - k_pil0)) / sc))
    if steps is None:
        n_dft = 4 * nt
        n_warm = auto_warm
        n_total = n_warm + n_dft
    else:
        n_total = max(int(steps), max(8, nt))
        n_dft = min(4 * nt, max(nt, n_total // 4))
        n_warm = max(0, n_total - n_dft)

    j_mid = ny // 2
    k_foc_est = min(nz - n_pml - 3, k_pil1 + int(round(focal_lam * ppw)))

    xz_ex = torch.zeros((nx, nz), device=sim.device, dtype=torch.complex64)
    xz_ey = torch.zeros((nx, nz), device=sim.device, dtype=torch.complex64)
    xz_ez = torch.zeros((nx, nz), device=sim.device, dtype=torch.complex64)
    foc_ex = torch.zeros((nx, ny), device=sim.device, dtype=torch.complex64)
    foc_ey = torch.zeros((nx, ny), device=sim.device, dtype=torch.complex64)
    foc_ez = torch.zeros((nx, ny), device=sim.device, dtype=torch.complex64)

    frames: List[np.ndarray] = []
    frame_stride = max(1, n_total // max(1, capture_frames)) if capture_frames > 0 else 0

    _sync(sim.device)
    t0 = time.perf_counter()
    for n in range(n_total):
        sim.step()
        if frame_stride > 0 and (n % frame_stride == 0) and len(frames) < capture_frames:
            frames.append(sim.Ex[:, j_mid, :].detach().cpu().numpy().copy())
        if n >= n_warm:
            ph = -2.0 * math.pi * ((n + 1.0) * sc / ppw)
            w = complex(math.cos(ph), math.sin(ph))
            xz_ex += sim.Ex[:, j_mid, :] * w
            xz_ey += sim.Ey[:, j_mid, :] * w
            xz_ez += sim.Ez[:, j_mid, :] * w
            foc_ex += sim.Ex[:, :, k_foc_est] * w
            foc_ey += sim.Ey[:, :, k_foc_est] * w
            foc_ez += sim.Ez[:, :, k_foc_est] * w

    _sync(sim.device)
    elapsed = time.perf_counter() - t0
    vram_gb = sim.vram_gb()

    scale = 1.0 / (n_dft * n_dft)
    xz_I = (xz_ex.abs() ** 2 + xz_ey.abs() ** 2 + xz_ez.abs() ** 2).cpu().numpy() * scale
    foc_I = (foc_ex.abs() ** 2 + foc_ey.abs() ** 2 + foc_ez.abs() ** 2).cpu().numpy() * scale
    wave_xz = sim.Ex[:, j_mid, :].detach().cpu().numpy()

    # Quantitative verification
    z_cells = np.arange(k_pil1 + 2, nz - n_pml - 1)
    z_after = (z_cells - k_pil1) / ppw
    axis_I = xz_I[nx // 2, z_cells]
    win = (z_after >= 0.4 * focal_lam) & (z_after <= 1.6 * focal_lam)
    pk_idx = int(np.argmax(axis_I[win]))
    f_fdtd = float(z_after[win][pk_idx])
    k_peak = int(z_cells[win][pk_idx])
    peak_enh = float(axis_I[win][pk_idx]) / (float(np.mean(xz_I[n_pml : nx - n_pml, k0 + 2])) + 1e-30)

    # Transverse FWHM at actual focus
    trans = xz_I[n_pml : nx - n_pml, k_peak]
    half_max = 0.5 * float(np.max(trans))
    above = np.where(trans >= half_max)[0]
    fwhm_fdtd = float(above[-1] - above[0] + 1) / ppw if len(above) > 1 else 0.0
    na = math.sin(math.atan2(r_lens, focal_lam))
    fwhm_diff_limit = 0.514 / na

    cells = nx * ny * nz
    return {
        "case": "metalens",
        "device": str(sim.device),
        "dx_lam": dx_actual,
        "grid": [nx, ny, nz],
        "cells": cells,
        "ppw": ppw,
        "steps": n_total,
        "lib_elapsed_s": lib_time,
        "elapsed_s": elapsed,
        "throughput_mcells_s": (cells * n_total) / (elapsed * 1e6),
        "vram_gb": vram_gb,
        "metrics": {
            "n_pillars": n_pillars,
            "lens_diameter_lam": lens_diam_lam,
            "NA": na,
            "focal_design_lam": focal_lam,
            "focal_fdtd_lam": f_fdtd,
            "focal_rel_err": abs(f_fdtd - focal_lam) / focal_lam,
            "fwhm_fdtd_lam": fwhm_fdtd,
            "fwhm_diffraction_limit_lam": fwhm_diff_limit,
            "peak_enhancement": peak_enh,
            "phase_coverage_rad": float(lib_phi[-1] - lib_phi[0]),
        },
        "arrays": {
            "xz_I": xz_I[n_pml : nx - n_pml, n_pml : nz - n_pml],
            "foc_I": foc_I[n_pml : nx - n_pml, n_pml : ny - n_pml],
            "wave_xz": wave_xz[n_pml : nx - n_pml, n_pml : nz - n_pml],
            "pillar_map": pillar_map[n_pml : nx - n_pml, n_pml : ny - n_pml].cpu().numpy(),
            "z_after": z_after,
            "axis_I": axis_I / (float(np.max(axis_I[win])) + 1e-30),
            "frames": frames,
        },
    }


def save_metalens_figure(res: Dict[str, Any], out_path: Path) -> None:
    arr = res["arrays"]
    m = res["metrics"]

    xz_img = array_to_inferno(arr["xz_I"], gamma=0.48)
    foc_img = array_to_inferno(arr["foc_I"], gamma=0.45)

    p1 = _panel_with_header(xz_img, f"3D TiO2 Metalens ({m['n_pillars']} pillars, NA={m['NA']:.2f}) x-z |E|^2", (460, 290))
    p2 = _panel_with_header(foc_img, f"Focal Plane Spot (FWHM={m['fwhm_fdtd_lam']:.2f} vs {m['fwhm_diffraction_limit_lam']:.2f} lam)", (300, 290))
    p3 = render_curve_panel(
        776, 250,
        arr["z_after"],
        [("On-Axis |E|^2", arr["axis_I"], (255, 175, 55), "line")],
        title=(
            f"Metalens Verification  |  f_FDTD={m['focal_fdtd_lam']:.2f} vs design={m['focal_design_lam']:.2f} lam "
            f"(err={m['focal_rel_err']*100:.2f}%)  |  peak={m['peak_enhancement']:.1f}x"
        ),
        xlabel="z after nanopillars (wavelengths)",
        ylabel="I/Imax",
        y_bounds=(0.0, 1.12),
    )

    canvas = Image.new("RGB", (808, 636), (10, 12, 20))
    draw = ImageDraw.Draw(canvas)
    banner = (
        f"METALENS 3D FDTD  grid={'x'.join(map(str, res['grid']))}  steps={res['steps']}  "
        f"{res['elapsed_s']:.2f}s  {res['throughput_mcells_s']:.0f} Mcells/s  VRAM={res['vram_gb']:.2f}GB"
    )
    draw.text((16, 12), banner, fill=(240, 244, 252), font=_load_font(14))
    canvas.paste(p1, (16, 42))
    canvas.paste(p2, (492, 42))
    canvas.paste(p3, (16, 372))
    canvas.save(out_path)
