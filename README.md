# computationExp — GPU Physics Showcase & Compute Scaling Suite

A self-contained PyTorch GPU scientific-computing showcase (zero SciPy / zero Matplotlib) controlled directly by **physical grid spacing (`--dx`)** or **render resolution (`--res`)**, with strict analytical verification and smooth scaling from seconds to **~10 GB VRAM / 10+ minutes**.

## Real Benchmarks on RTX 5070 Ti (16 GB)

| Showcase | Command | Computed Grid / Rays | Time | Throughput | Peak VRAM | Verification |
| --- | --- | --- | --- | --- | --- | --- |
| **3D Metalens** | `sim_metalens.py --dx 0.05` | `224×224×198` (1430 steps) | `8.87 s` | `1601 Mcells/s` | `0.75 GB` | FWHM `0.80λ` vs `0.77λ`, peak `29.0×` |
| **3D Metalens** | `sim_metalens.py --dx 0.03` | `360×360×317` (2312 steps) | `60.40 s` | `1573 Mcells/s` | `3.07 GB` | FWHM `0.81λ` vs `0.77λ`, peak `49.8×` |
| **3D Fluid LBM** | `sim_fluid.py --dx 0.05` | `240×120×48` (7000 steps) | `45.65 s` | `212 MLUPS` | `0.32 GB` | Kármán vortex street ($Re=150$) |
| **3D Fluid LBM** | `sim_fluid.py --dx 0.025 --steps 1000` | `480×240×96` (1000 steps) | `62.44 s` | `177 MLUPS` | `2.57 GB` | Heavy VRAM scaling check |
| **GR Black Hole** | `sim_blackhole.py --res 1920x1080 --spp 4` | `8.3 M` RK4 geodesics | `3.79 s` | `2.19 Mrays/s` | `0.14 GB` | Shadow $R$ err `2.90%` vs $b_c=\frac{3\sqrt{3}}{2}r_s$ |
| **GR Black Hole** | `sim_blackhole.py --res 3840x2160 --spp 8` | `66.4 M` RK4 geodesics | `25.39 s` | `2.61 Mrays/s` | `0.28 GB` | True 4K UHD, shadow $R$ err `2.90%` |

## Calibrated ~10 GB VRAM / ~10-Minute Heavy Commands

```bash
PY=/home/kuai/venv/llm/bin/python

# 1. 3D Metalens (~9.8 GB VRAM, ~5 min single-λ; run 2-3x or smaller dx for 10+ min)
$PY sim_metalens.py --dx 0.02

# 2. 3D Fluid LBM (~8.5 GB VRAM, ~12 min for 3600 steps)
$PY sim_fluid.py --dx 0.017 --steps 3600

# 3. GR Black Hole (pure FLOPS: ~10 min at 4K x 192 SPP, or 180-frame 1080p flyby GIF)
$PY sim_blackhole.py --res 3840x2160 --spp 192
$PY sim_blackhole.py --res 1920x1080 --orbit-frames 180
```

## Optical Yee-FDTD Classic Suite (Airy / Fresnel RGB / Mie)

```bash
$PY run_case.py --case all --ppw 12 --gif
$PY run_case.py --case mie --grid 180x180x228 --steps 2200 --radius-lam 2.5
$PY run_case.py --case mie-sweep --ppw 14 --sweep-points 8
```
