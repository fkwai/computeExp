#!/usr/bin/env python3
"""GPU-accelerated 3D Lattice-Boltzmann (D3Q19) fluid flow past a cylinder
(3D Karman Vortex Street) with Strouhal number verification & GIF animation.

Memory footprint: ~152 bytes/cell (double-buffered 19 float32 distributions).
  - Quick test : --grid 160x80x32  --steps 2500   (~0.07 GB VRAM, ~3s on RTX 5070 Ti)
  - Heavy 10GB : --grid 640x320x320 --steps 8000  (~10.0 GB VRAM, ~15 min on RTX 5070 Ti)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw

from optfdtd.viz import _load_font, _panel_with_header, array_to_inferno, array_to_rdbu, render_curve_panel, save_wave_gif

# D3Q19 lattice velocities (cx, cy, cz), weights w, and opposite directions opp
CX = [0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0]
CY = [0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1]
CZ = [0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1]
W = [1 / 3] + [1 / 18] * 6 + [1 / 36] * 12
OPP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17]


def _parse_grid(spec: str) -> Tuple[int, int, int]:
    parts = [int(p) for p in spec.lower().replace(",", "x").split("x") if p.strip()]
    if len(parts) == 1:
        n = parts[0]
        return (n, max(32, n // 2), max(16, n // 4))
    if len(parts) == 3:
        return (parts[0], parts[1], parts[2])
    raise ValueError(f"Invalid --grid '{spec}': expected N or NxNxN")


def _equilibrium(
    rho: torch.Tensor,
    ux: torch.Tensor,
    uy: torch.Tensor,
    uz: torch.Tensor,
    cx_t: torch.Tensor,
    cy_t: torch.Tensor,
    cz_t: torch.Tensor,
    w_t: torch.Tensor,
) -> torch.Tensor:
    u2 = ux * ux + uy * uy + uz * uz
    # (19, nx, ny, nz)
    cu = cx_t * ux[None] + cy_t * uy[None] + cz_t * uz[None]
    return w_t * rho[None] * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2[None])


def run_fluid_lbm(
    dx: float = 0.075,
    grid: Optional[Tuple[int, int, int]] = None,
    steps: Optional[int] = None,
    reynolds: float = 150.0,
    u0: float = 0.08,
    device: str = "cuda:0",
    capture_frames: int = 0,
) -> Dict[str, Any]:
    dev = torch.device(device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu")

    # Fixed physical wind-tunnel dimensions in units of cylinder diameter D:
    # Lx = 12 D, Ly = 6 D, Lz = 2.4 D
    if grid is not None:
        nx, ny, nz = grid
        cyl_d = max(8.0, ny / 6.0)
        dx_actual = 1.0 / cyl_d
    else:
        dx_actual = float(dx)
        cyl_d = max(8.0, 1.0 / dx_actual)
        nx = int(round(12.0 * cyl_d))
        ny = int(round(6.0 * cyl_d))
        nz = max(16, int(round(2.4 * cyl_d)))

    cyl_x = nx // 4
    cyl_y = ny // 2 + 1
    cyl_r = 0.5 * cyl_d

    # Auto steps: ~28 convective times (D / u0) -> ~5 full Karman shedding cycles regardless of dx
    if steps is None:
        steps = int(round(28.0 * cyl_d / u0))

    # Kinematic viscosity nu = u0 * D / Re; relaxation time tau = 3*nu + 0.5
    nu = u0 * cyl_d / reynolds
    tau = 3.0 * nu + 0.5
    omega = 1.0 / tau

    cx_t = torch.tensor(CX, device=dev, dtype=torch.float32).view(19, 1, 1, 1)
    cy_t = torch.tensor(CY, device=dev, dtype=torch.float32).view(19, 1, 1, 1)
    cz_t = torch.tensor(CZ, device=dev, dtype=torch.float32).view(19, 1, 1, 1)
    w_t = torch.tensor(W, device=dev, dtype=torch.float32).view(19, 1, 1, 1)
    opp_t = torch.tensor(OPP, device=dev, dtype=torch.long)

    # Solid cylinder mask (nx, ny, 1) broadcast across z
    ix = torch.arange(nx, device=dev, dtype=torch.float32)
    iy = torch.arange(ny, device=dev, dtype=torch.float32)
    solid_xy = ((ix[:, None] - cyl_x) ** 2 + (iy[None, :] - cyl_y) ** 2) <= (cyl_r * cyl_r)
    solid = solid_xy[:, :, None].expand(nx, ny, nz)

    # Initialize uniform flow + tiny transverse perturbation behind cylinder to trigger shedding
    rho = torch.ones((nx, ny, nz), device=dev, dtype=torch.float32)
    ux = torch.full((nx, ny, nz), u0, device=dev, dtype=torch.float32)
    uy = (
        0.04 * u0 * torch.sin(2.0 * math.pi * iy[None, :, None] / ny) * torch.exp(
            -((ix[:, None, None] - (cyl_x + cyl_d)) / (2.0 * cyl_d)) ** 2
        )
    ).expand(nx, ny, nz).clone()
    uz = torch.zeros((nx, ny, nz), device=dev, dtype=torch.float32)
    ux[solid] = 0.0
    uy[solid] = 0.0

    f = _equilibrium(rho, ux, uy, uz, cx_t, cy_t, cz_t, w_t)
    f_next = torch.empty_like(f)

    # Precomputed equilibrium inflow slice at x=0
    rho_in = torch.ones((1, ny, nz), device=dev, dtype=torch.float32)
    ux_in = torch.full((1, ny, nz), u0, device=dev, dtype=torch.float32)
    zeros_in = torch.zeros((1, ny, nz), device=dev, dtype=torch.float32)
    feq_in = _equilibrium(rho_in, ux_in, zeros_in, zeros_in, cx_t, cy_t, cz_t, w_t)[:, 0, :, :]

    # Wake probe for Strouhal number measurement
    px = min(nx - 6, int(round(cyl_x + 3.0 * cyl_d)))
    py = cyl_y
    pz = nz // 2
    probe_uy = np.zeros(steps, dtype=np.float64)

    frames: List[np.ndarray] = []
    frame_stride = max(1, steps // max(1, capture_frames)) if capture_frames > 0 else 0

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()

    for n in range(steps):
        # 1. Macroscopic moments
        rho = f.sum(dim=0)
        inv_rho = rho.reciprocal()
        ux = (f * cx_t).sum(dim=0) * inv_rho
        uy = (f * cy_t).sum(dim=0) * inv_rho
        uz = (f * cz_t).sum(dim=0) * inv_rho

        probe_uy[n] = float(uy[px, py, pz].item())

        if frame_stride > 0 and (n % frame_stride == 0) and len(frames) < capture_frames:
            ux_m = ux[:, :, pz]
            uy_m = uy[:, :, pz]
            vort = (uy_m[2:, 1:-1] - uy_m[:-2, 1:-1]) - (ux_m[1:-1, 2:] - ux_m[1:-1, :-2])
            frames.append(vort.T.detach().cpu().numpy().copy())

        # 2. BGK collision (in-place on f)
        feq = _equilibrium(rho, ux, uy, uz, cx_t, cy_t, cz_t, w_t)
        f_bounce = f[:, solid].index_select(0, opp_t)
        f.mul_(1.0 - omega).add_(feq, alpha=omega)
        f[:, solid] = f_bounce

        # 3. Streaming step (periodic in y, z; open in x)
        for i in range(19):
            f_next[i] = torch.roll(f[i], shifts=(CX[i], CY[i], CZ[i]), dims=(0, 1, 2))

        # 4. Inflow (x=0) & outflow (x=nx-1) BCs
        f_next[:, 0, :, :] = feq_in
        f_next[:, -1, :, :] = f_next[:, -2, :, :]

        f, f_next = f_next, f

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = time.perf_counter() - t0
    vram_gb = (torch.cuda.memory_allocated(dev) / (1024 ** 3)) if dev.type == "cuda" else 0.0

    # Final mid-plane vorticity and velocity magnitude
    rho = f.sum(dim=0)
    ux = (f * cx_t).sum(dim=0) / rho
    uy = (f * cy_t).sum(dim=0) / rho
    uz = (f * cz_t).sum(dim=0) / rho

    ux_m = ux[:, :, pz].detach().cpu().numpy()
    uy_m = uy[:, :, pz].detach().cpu().numpy()
    speed_m = np.sqrt(ux_m ** 2 + uy_m ** 2).T
    vort_m = ((uy_m[2:, 1:-1] - uy_m[:-2, 1:-1]) - (ux_m[1:-1, 2:] - ux_m[1:-1, :-2])).T

    # Compute Strouhal number St = f_shed * D / u0 from second half of probe time series
    sig = probe_uy[steps // 2 :]
    sig = sig - np.mean(sig)
    spec = np.abs(np.fft.rfft(sig))
    freqs = np.fft.rfftfreq(len(sig), d=1.0)
    # Ignore DC
    pk = int(np.argmax(spec[1:])) + 1
    f_shed = float(freqs[pk])
    st_lbm = f_shed * cyl_d / u0
    # Classic Roshko / Williamson empirical formula for Re in [50, 200]: St = 0.212 * (1 - 21.2 / Re)
    st_theory = 0.212 * (1.0 - 21.2 / reynolds)
    st_rel_err = abs(st_lbm - st_theory) / st_theory

    cells = nx * ny * nz
    return {
        "case": "fluid_lbm",
        "device": str(dev),
        "dx_D": dx_actual,
        "grid": [nx, ny, nz],
        "cells": cells,
        "steps": steps,
        "elapsed_s": elapsed,
        "throughput_mlups": (cells * steps) / (elapsed * 1e6),
        "vram_gb": vram_gb,
        "metrics": {
            "reynolds": reynolds,
            "tau": tau,
            "cylinder_diameter_cells": cyl_d,
            "strouhal_lbm": st_lbm,
            "strouhal_theory": st_theory,
            "strouhal_rel_err": st_rel_err,
            "max_speed_over_u0": float(np.max(speed_m) / u0),
        },
        "arrays": {
            "vort": vort_m,
            "speed": speed_m,
            "probe_t": np.arange(steps, dtype=np.float64),
            "probe_uy": probe_uy / u0,
            "cyl": (cyl_x, cyl_y, cyl_r),
            "frames": frames,
        },
    }


def save_fluid_figure(res: Dict[str, Any], out_path: Path) -> None:
    arr = res["arrays"]
    m = res["metrics"]
    vort_img = array_to_rdbu(arr["vort"], vmax_pct=99.0)
    spd_img = array_to_inferno(arr["speed"], gamma=0.75, vmax_pct=99.5)

    p1 = _panel_with_header(vort_img, f"3D LBM Vorticity (Re={m['reynolds']:.0f}, z-midplane)", (380, 220))
    p2 = _panel_with_header(spd_img, f"Flow Speed |u| (max={m['max_speed_over_u0']:.2f} U0)", (380, 220))
    p3 = render_curve_panel(
        776, 230,
        arr["probe_t"],
        [("Wake Probe uy/U0", arr["probe_uy"], (90, 215, 255), "line")],
        title=f"Karman Vortex Shedding  |  St_LBM={m['strouhal_lbm']:.4f} vs Roshko={m['strouhal_theory']:.4f} (err={m['strouhal_rel_err']*100:.2f}%)",
        xlabel="time step",
        ylabel="uy/U0",
    )

    canvas = Image.new("RGB", (808, 548), (10, 12, 20))
    draw = ImageDraw.Draw(canvas)
    banner = (
        f"3D FLUID LBM (D3Q19)  grid={'x'.join(map(str, res['grid']))}  steps={res['steps']}  "
        f"{res['elapsed_s']:.2f}s  {res['throughput_mlups']:.0f} MLUPS  VRAM={res['vram_gb']:.2f}GB"
    )
    draw.text((16, 12), banner, fill=(240, 244, 252), font=_load_font(14))
    canvas.paste(p1, (16, 42))
    canvas.paste(p2, (412, 42))
    canvas.paste(p3, (16, 302))
    canvas.save(out_path)


def main() -> None:
    ap = argparse.ArgumentParser(description="3D GPU Lattice-Boltzmann (D3Q19) vortex street showcase")
    ap.add_argument("--dx", type=float, default=0.075, help="Physical grid spacing in units of cylinder diameter D (e.g. 0.075, 0.04, 0.02)")
    ap.add_argument("--grid", type=str, default=None, help="Optional explicit 3D grid NxNxN (overrides --dx)")
    ap.add_argument("--steps", type=int, default=None, help="Explicit time steps (default: auto 28 convective times)")
    ap.add_argument("--re", type=float, default=150.0, help="Reynolds number")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()

    grid = _parse_grid(args.grid) if args.grid else None
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    res = run_fluid_lbm(dx=args.dx, grid=grid, steps=args.steps, reynolds=args.re, device=args.device, capture_frames=40 if args.gif else 0)
    tag = f"dx{res['dx_D']:.4g}_{'x'.join(map(str, res['grid']))}"
    fig_path = out_dir / f"fluid_{tag}.png"
    save_fluid_figure(res, fig_path)
    m = res["metrics"]
    print(
        f"[fluid_lbm] dx={res['dx_D']:.4f} D -> grid={res['grid']} steps={res['steps']} | {res['elapsed_s']:.2f}s "
        f"({res['throughput_mlups']:.0f} MLUPS, VRAM={res['vram_gb']:.2f}GB) | "
        f"St={m['strouhal_lbm']:.4f} vs theory={m['strouhal_theory']:.4f} (err={m['strouhal_rel_err']*100:.2f}%) -> {fig_path}"
    )
    if args.gif and res["arrays"]["frames"]:
        gif_path = out_dir / f"fluid_{tag}_vortex.gif"
        save_wave_gif(res["arrays"]["frames"], gif_path, size=(520, 260), fps=14)
        print(f"  saved animation -> {gif_path}")

    summary = {k: v for k, v in res.items() if k != "arrays"}
    (out_dir / f"fluid_{tag}.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
