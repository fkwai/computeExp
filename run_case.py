#!/usr/bin/env python3
"""CLI runner for GPU-accelerated 3D Yee-FDTD showcase & scaling benchmarks.

Control compute scale directly with grid size (`--grid` or `--ppw`) and time stepping (`--sc`, `--steps`).

Examples:
  python run_case.py --case all --ppw 12 --gif
  python run_case.py --case mie --grid 160x160x200 --steps 1500
  python run_case.py --case mie --ppw 20 --radius-lam 2.5
  python run_case.py --case mie-sweep --ppw 14 --sweep-points 8
  python run_case.py --case mie --grid 80 --device cpu   # CPU vs GPU comparison
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from optfdtd.cases import run_airy, run_fresnel, run_mie
from optfdtd.theory import mie_qsca_curve
from optfdtd.viz import (
    save_airy_figure,
    save_fresnel_figure,
    save_mie_figure,
    save_mie_sweep_figure,
    save_wave_gif,
)


def _parse_grid(spec: Optional[str]) -> Optional[Tuple[int, int, int]]:
    if not spec:
        return None
    parts = [int(p) for p in spec.lower().replace(",", "x").split("x") if p.strip()]
    if len(parts) == 1:
        return (parts[0], parts[0], parts[0])
    if len(parts) == 3:
        return (parts[0], parts[1], parts[2])
    raise ValueError(f"Invalid --grid '{spec}': expected N or NxNxN (e.g. 128 or 160x160x200)")


def _strip_arrays(res: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in res.items() if k != "arrays"}


def _mie_worker(args_tuple):
    ppw, sc, n_pml, grid, steps, device, r_lam, n_refr = args_tuple
    res = run_mie(
        ppw=ppw, sc=sc, n_pml=n_pml, grid=grid, steps=steps,
        radius_lam=r_lam, n_refr=n_refr, device=device, capture_frames=0,
    )
    return _strip_arrays(res)


def run_mie_sweep(
    ppw: float,
    sc: float,
    n_pml: int,
    grid: Optional[Tuple[int, int, int]],
    steps: Optional[int],
    n_points: int,
    n_refr: float,
    out_dir: Path,
    device: str,
) -> Dict[str, Any]:
    radii = np.linspace(0.55, 1.85, n_points)
    n_gpus = torch.cuda.device_count() if (device.startswith("cuda") and torch.cuda.is_available()) else 0

    t0 = time.perf_counter()
    if n_gpus > 1:
        tasks = [
            (ppw, sc, n_pml, grid, steps, f"cuda:{i % n_gpus}", float(r), n_refr)
            for i, r in enumerate(radii)
        ]
        with ProcessPoolExecutor(max_workers=n_gpus) as ex:
            results = list(ex.map(_mie_worker, tasks))
    else:
        results = [_mie_worker((ppw, sc, n_pml, grid, steps, device, float(r), n_refr)) for r in radii]
    total_elapsed = time.perf_counter() - t0

    x_fdtd = np.array([r["metrics"]["size_parameter_x"] for r in results])
    q_fdtd = np.array([r["metrics"]["Q_sca_fdtd"] for r in results])
    errs = np.array([r["metrics"]["Q_sca_rel_err"] for r in results])
    mean_err = float(np.mean(errs))

    x_curve = np.linspace(float(x_fdtd[0]) * 0.85, float(x_fdtd[-1]) * 1.05, 300)
    q_curve = mie_qsca_curve(x_curve, n_refr=n_refr)

    tag = f"ppw{ppw:.0f}" if grid is None else f"{grid[0]}x{grid[1]}x{grid[2]}"
    fig_path = out_dir / f"mie_sweep_{tag}.png"
    save_mie_sweep_figure(x_curve, q_curve, x_fdtd, q_fdtd, n_refr, mean_err, total_elapsed, fig_path)

    summary = {
        "case": "mie-sweep",
        "ppw": ppw,
        "sc": sc,
        "gpus_used": max(1, n_gpus) if device.startswith("cuda") else 0,
        "n_points": n_points,
        "n_refr": n_refr,
        "mean_Q_sca_rel_err": mean_err,
        "total_elapsed_s": total_elapsed,
        "points": results,
    }
    (out_dir / f"mie_sweep_{tag}.json").write_text(json.dumps(summary, indent=2))
    print(f"[mie-sweep] {n_points} pts in {total_elapsed:.2f}s | mean Q_sca err={mean_err*100:.2f}% | saved {fig_path}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="3D GPU Yee-FDTD showcase & scaling runner")
    ap.add_argument("--case", choices=["airy", "fresnel", "mie", "all", "mie-sweep"], default="all")
    ap.add_argument("--ppw", type=float, default=12.0, help="Cells per wavelength (ignored if --grid is set)")
    ap.add_argument("--grid", type=str, default=None, help="Explicit 3D grid size: N or NxNxN (e.g. 128 or 160x160x200)")
    ap.add_argument("--sc", type=float, default=0.5, help="Courant number c*dt/dx (< 0.577)")
    ap.add_argument("--steps", type=int, default=None, help="Explicit total time steps (default: auto from transit+DFT)")
    ap.add_argument("--n-pml", type=int, default=10, help="PML thickness in cells")
    ap.add_argument("--device", default="cuda:0")

    # Optional physical geometry parameters
    ap.add_argument("--radius-lam", type=float, default=1.5, help="Mie sphere radius in wavelengths")
    ap.add_argument("--n-refr", type=float, default=1.60, help="Mie sphere refractive index")
    ap.add_argument("--fzp-zones", type=int, default=6, help="Fresnel zone plate zone count")
    ap.add_argument("--airy-d-lam", type=float, default=2.0, help="Airy aperture diameter in wavelengths")
    ap.add_argument("--airy-z-lam", type=float, default=7.0, help="Airy propagation distance in wavelengths")
    ap.add_argument("--no-rgb", action="store_true", help="Single wavelength for Fresnel instead of 3-wavelength RGB")
    ap.add_argument("--gif", action="store_true", help="Also export wave-propagation animated GIF")
    ap.add_argument("--sweep-points", type=int, default=8, help="Number of points for mie-sweep")
    ap.add_argument("--out", default="runs", help="Output directory")
    args = ap.parse_args()

    grid = _parse_grid(args.grid)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_frames = 36 if args.gif else 0

    if args.case == "mie-sweep":
        run_mie_sweep(
            ppw=args.ppw, sc=args.sc, n_pml=args.n_pml, grid=grid, steps=args.steps,
            n_points=args.sweep_points, n_refr=args.n_refr, out_dir=out_dir, device=args.device,
        )
        return

    cases = ["airy", "fresnel", "mie"] if args.case == "all" else [args.case]
    all_summaries: List[Dict[str, Any]] = []

    for c in cases:
        if c == "airy":
            res = run_airy(
                ppw=args.ppw, sc=args.sc, n_pml=args.n_pml, grid=grid, steps=args.steps,
                d_lam=args.airy_d_lam, z_prop_lam=args.airy_z_lam,
                device=args.device, capture_frames=n_frames,
            )
            tag = "x".join(map(str, res["grid"]))
            fig_path = out_dir / f"airy_{tag}.png"
            save_airy_figure(res, fig_path)
            m = res["metrics"]
            print(
                f"[airy] grid={res['grid']} ppw={res['ppw']:.1f} steps={res['steps']} | {res['elapsed_s']:.2f}s "
                f"({res['throughput_mcells_s']:.0f} Mcells/s, VRAM={res['vram_gb']:.2f}GB) | "
                f"L2 err={m['airy_l2_rel_err']*100:.2f}%, 1st-zero err={m['first_zero_rel_err']*100:.2f}% -> {fig_path}"
            )
        elif c == "fresnel":
            res = run_fresnel(
                ppw=args.ppw, sc=args.sc, n_pml=args.n_pml, grid=grid, steps=args.steps,
                n_zones=args.fzp_zones, device=args.device, rgb=not args.no_rgb, capture_frames=n_frames,
            )
            tag = "x".join(map(str, res["grid"]))
            fig_path = out_dir / f"fresnel_{tag}.png"
            save_fresnel_figure(res, fig_path)
            m = res["metrics"]
            print(
                f"[fresnel] grid={res['grid']} ppw={res['ppw']:.1f} steps={res['steps']} | {res['elapsed_s']:.2f}s "
                f"({res['throughput_mcells_s']:.0f} Mcells/s, VRAM={res['vram_gb']:.2f}GB) | "
                f"mean focal err={m['mean_focal_rel_err']*100:.2f}% -> {fig_path}"
            )
        elif c == "mie":
            res = run_mie(
                ppw=args.ppw, sc=args.sc, n_pml=args.n_pml, grid=grid, steps=args.steps,
                radius_lam=args.radius_lam, n_refr=args.n_refr,
                device=args.device, capture_frames=n_frames,
            )
            tag = "x".join(map(str, res["grid"]))
            fig_path = out_dir / f"mie_{tag}.png"
            save_mie_figure(res, fig_path)
            m = res["metrics"]
            print(
                f"[mie] grid={res['grid']} ppw={res['ppw']:.1f} steps={res['steps']} | {res['elapsed_s']:.2f}s "
                f"({res['throughput_mcells_s']:.0f} Mcells/s, VRAM={res['vram_gb']:.2f}GB) | "
                f"Q_sca={m['Q_sca_fdtd']:.4f} vs theory={m['Q_sca_theory']:.4f} "
                f"(err={m['Q_sca_rel_err']*100:.2f}%), nanojet={m['nanojet_peak_enhancement']:.1f}x -> {fig_path}"
            )

        if args.gif and res["arrays"].get("frames"):
            gif_path = out_dir / f"{c}_{tag}_wave.gif"
            save_wave_gif(res["arrays"]["frames"], gif_path)
            print(f"  saved animation -> {gif_path}")

        summary = _strip_arrays(res)
        (out_dir / f"{c}_{tag}.json").write_text(json.dumps(summary, indent=2))
        all_summaries.append(summary)

    if len(all_summaries) > 1:
        (out_dir / "summary_all.json").write_text(json.dumps(all_summaries, indent=2))


if __name__ == "__main__":
    main()
