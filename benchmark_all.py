#!/usr/bin/env python3
"""Unified benchmark runner for the 3 flagship GPU physics showcases:
  1. 3D Metalens (Yee-FDTD)       -- memory-bandwidth + fine 3D dielectric geometry
  2. 3D Fluid LBM (D3Q19)         -- heavy VRAM transient vortex shedding
  3. GR Black Hole (RK4 Geodesics)-- pure FLOPS + linear multi-GPU scaling

Modes:
  --mode quick  : ~20s total sanity check (< 1 GB VRAM)
  --mode medium : ~2-3 min total (~3 GB VRAM)
  --mode heavy  : ~20-30 min total (~8-10 GB VRAM, ~10 min/case for auto-compute demos)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch

MODES: Dict[str, List[List[str]]] = {
    "quick": [
        ["sim_metalens.py", "--dx", "0.07"],
        ["sim_fluid.py", "--dx", "0.075", "--steps", "2000"],
        ["sim_blackhole.py", "--res", "960x540", "--spp", "2"],
    ],
    "medium": [
        ["sim_metalens.py", "--dx", "0.035"],
        ["sim_fluid.py", "--dx", "0.035", "--steps", "2000"],
        ["sim_blackhole.py", "--res", "3840x2160", "--spp", "8"],
    ],
    "heavy": [
        ["sim_metalens.py", "--dx", "0.022", "--steps", "6500"],
        ["sim_fluid.py", "--dx", "0.017", "--steps", "3600"],
        ["sim_blackhole.py", "--res", "3840x2160", "--spp", "192"],
    ],
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Run all 3 GPU physics benchmarks")
    ap.add_argument("--mode", choices=list(MODES.keys()), default="quick")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()

    dev_name = torch.cuda.get_device_name(0) if (args.device.startswith("cuda") and torch.cuda.is_available()) else "CPU"
    print(f"=== computeExp benchmark | mode={args.mode} | device={args.device} ({dev_name}) ===")

    root = Path(__file__).resolve().parent
    records = []
    t_all = time.perf_counter()

    for cmd_parts in MODES[args.mode]:
        cmd = [sys.executable, str(root / cmd_parts[0]), *cmd_parts[1:], "--device", args.device, "--out", args.out]
        print(f"\n>>> Running: {' '.join(cmd_parts)}")
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=root, check=True)
        dt = time.perf_counter() - t0
        records.append({"cmd": " ".join(cmd_parts), "wall_s": round(dt, 2), "returncode": proc.returncode})

    total_s = time.perf_counter() - t_all
    report = {
        "mode": args.mode,
        "device": args.device,
        "device_name": dev_name,
        "total_wall_s": round(total_s, 2),
        "runs": records,
    }
    out_path = Path(args.out) / f"benchmark_{args.mode}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n=== Completed mode={args.mode} in {total_s:.2f}s | report -> {out_path} ===")


if __name__ == "__main__":
    main()
