#!/usr/bin/env python3
"""Run full-wave 3D Metalens FDTD showcase controlled by physical grid spacing --dx (in wavelengths).

Examples:
  python sim_metalens.py --dx 0.07 --gif        # ~166x166x147 (~0.3 GB VRAM, ~2s)
  python sim_metalens.py --dx 0.035             # ~311x311x274 (~2.1 GB VRAM, ~25s)
  python sim_metalens.py --dx 0.022             # ~484x484x425 (~8.0 GB VRAM, ~3 min)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Tuple

from optfdtd.metalens import run_metalens, save_metalens_figure
from optfdtd.viz import save_wave_gif


def _parse_grid(spec: Optional[str]) -> Optional[Tuple[int, int, int]]:
    if not spec:
        return None
    parts = [int(p) for p in spec.lower().replace(",", "x").split("x") if p.strip()]
    if len(parts) == 1:
        return (parts[0], parts[0], parts[0])
    if len(parts) == 3:
        return (parts[0], parts[1], parts[2])
    raise ValueError(f"Invalid --grid '{spec}': expected N or NxNxN")


def main() -> None:
    ap = argparse.ArgumentParser(description="3D TiO2 Metalens full-wave FDTD showcase")
    ap.add_argument("--dx", type=float, default=0.0625, help="Physical grid spacing in wavelengths (e.g. 0.06, 0.04, 0.022)")
    ap.add_argument("--grid", type=str, default=None, help="Optional explicit 3D grid N or NxNxN (overrides --dx)")
    ap.add_argument("--steps", type=int, default=None, help="Explicit total time steps (default: auto)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--gif", action="store_true", help="Export wave propagation GIF")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()

    grid = _parse_grid(args.grid)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    res = run_metalens(dx=args.dx, grid=grid, steps=args.steps, device=args.device, capture_frames=36 if args.gif else 0)
    tag = f"dx{res['dx_lam']:.4g}_{'x'.join(map(str, res['grid']))}"
    fig_path = out_dir / f"metalens_{tag}.png"
    save_metalens_figure(res, fig_path)

    m = res["metrics"]
    print(
        f"[metalens] dx={res['dx_lam']:.4f} lam -> grid={res['grid']} pillars={m['n_pillars']} steps={res['steps']} | "
        f"{res['elapsed_s']:.2f}s (lib={res['lib_elapsed_s']:.2f}s, {res['throughput_mcells_s']:.0f} Mcells/s, VRAM={res['vram_gb']:.2f}GB) | "
        f"f={m['focal_fdtd_lam']:.2f} vs {m['focal_design_lam']:.2f} (err={m['focal_rel_err']*100:.2f}%), "
        f"FWHM={m['fwhm_fdtd_lam']:.2f} vs diff_lim={m['fwhm_diffraction_limit_lam']:.2f}, peak={m['peak_enhancement']:.1f}x -> {fig_path}"
    )
    if args.gif and res["arrays"]["frames"]:
        gif_path = out_dir / f"metalens_{tag}_wave.gif"
        save_wave_gif(res["arrays"]["frames"], gif_path)
        print(f"  saved animation -> {gif_path}")

    summary = {k: v for k, v in res.items() if k != "arrays"}
    (out_dir / f"metalens_{tag}.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
