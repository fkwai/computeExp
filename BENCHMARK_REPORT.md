# computeExp Local Benchmark Report

> Local hardware verification & GPU vs CPU scaling report for [fkwai/computeExp](https://github.com/fkwai/computeExp).

## 1. Test Environment

| Component | Specification |
| --- | --- |
| **CPU** | AMD Ryzen 7 9700X 8-Core Processor (16 threads) |
| **System RAM** | 30 GiB |
| **GPU** | NVIDIA GeForce RTX 5070 Ti (16,303 MiB VRAM, Driver `595.112.07`) |
| **Runtime** | Python 3.12 · PyTorch `2.7.0+cu128` · CUDA 12.8 |
| **Date** | 2026-12-23 |

---

## 2. CPU vs GPU Speedup (`--mode quick`, Identical Parameters)

All three physics showcases were executed with identical physical step sizes and iteration counts on **AMD Ryzen 7 9700X (CPU)** vs **NVIDIA RTX 5070 Ti (GPU)**:

| Showcase | Parameters | Computed Grid / Rays | CPU Time (Throughput) | GPU Time (Throughput) | GPU VRAM | **GPU Speedup** | Physics Verification |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **3D Metalens (Yee-FDTD)** | `--dx 0.07` | `166×166×147` (`1048 steps`) | `71.44 s` (`59 Mcells/s`) | **`1.90 s`** (`2230 Mcells/s`) | `0.31 GB` | **37.6×** | FWHM `0.77λ` vs diff-limit `0.77λ`, peak `25.4×` |
| **3D Fluid LBM (D3Q19)** | `--dx 0.075 --steps 2000` | `160×80×32` (`2000 steps`) | `154.92 s` (`5 MLUPS`) | **`3.18 s`** (`257 MLUPS`) | `0.10 GB` | **48.7×** | $St = 0.1667$ vs Roshko `0.1820` (`8.44%` err) |
| **GR Black Hole (RK4)** | `--res 960x540 --spp 2` | `1.04 M` geodesics | `12.27 s` (`0.08 Mrays/s`) | **`0.80 s`** (`1.30 Mrays/s`) | `0.10 GB` | **15.3×** | Shadow $R$ `102.54 px` vs GR `99.65 px` (`2.90%` err) |
| **Full Suite Wall Time** | `benchmark_all.py --mode quick` | All 3 cases + PNG export | `244.26 s` (~4.1 min) | **`13.70 s`** | `≤ 0.31 GB` | **17.8×** (end-to-end) | Exact numerical match between CPU & GPU |

---

## 3. GPU Scale-Up Performance (`quick` → `medium` → High-Res)

Scaling down the physical spacing `--dx` (or increasing `--res` / `--spp`) smoothly scales VRAM and compute while maintaining near-constant GPU throughput:

| Showcase | Command | Computed Grid / Rays | GPU Time | Throughput | Peak VRAM | Verification / Visual Highlights |
| --- | --- | --- | --- | --- | --- | --- |
| **3D Metalens** | `sim_metalens.py --dx 0.07` | `166×166×147` (`1048 steps`) | `1.90 s` | `2230 Mcells/s` | `0.31 GB` | Peak `25.4×`, FWHM `0.77λ` |
| **3D Metalens** | `sim_metalens.py --dx 0.05` | `224×224×198` (`1430 steps`) | `8.87 s` | `1601 Mcells/s` | `0.75 GB` | Peak `29.0×`, FWHM `0.80λ` |
| **3D Metalens** | `sim_metalens.py --dx 0.035` | `311×311×274` (`2001 steps`) | `33.77 s` | `1570 Mcells/s` | `2.00 GB` | Peak `34.8×`, FWHM `0.81λ` |
| **3D Metalens** | `sim_metalens.py --dx 0.03` | `360×360×317` (`2312 steps`) | `60.40 s` | `1573 Mcells/s` | `3.07 GB` | Peak **`49.8×`**, razor-sharp Airy focus |
| **3D Fluid LBM** | `sim_fluid.py --dx 0.075 --steps 2000` | `160×80×32` (`2000 steps`) | `3.18 s` | `257 MLUPS` | `0.10 GB` | $St = 0.1667$ (`8.44%` err) |
| **3D Fluid LBM** | `sim_fluid.py --dx 0.05` | `240×120×48` (`7000 steps`) | `45.65 s` | `212 MLUPS` | `0.32 GB` | Full rolling Kármán vortex street |
| **3D Fluid LBM** | `sim_fluid.py --dx 0.035 --steps 2000` | `343×171×69` (`2000 steps`) | `41.48 s` | `195 MLUPS` | `0.94 GB` | High-res 3D shear layers |
| **3D Fluid LBM** | `sim_fluid.py --dx 0.025 --steps 1000` | `480×240×96` (`1000 steps`) | `62.44 s` | `177 MLUPS` | `2.57 GB` | Heavy VRAM bandwidth test |
| **GR Black Hole** | `sim_blackhole.py --res 960x540 --spp 2` | `1.04 M` geodesics | `0.80 s` | `1.30 Mrays/s` | `0.10 GB` | Shadow $R$ err `2.90%` |
| **GR Black Hole** | `sim_blackhole.py --res 1920x1080 --spp 4` | `8.29 M` geodesics | `3.79 s` | `2.19 Mrays/s` | `0.14 GB` | Full HD 1080p |
| **GR Black Hole** | `sim_blackhole.py --res 3840x2160 --spp 8` | `66.36 M` geodesics | `25.59 s` | `2.59 Mrays/s` | `0.28 GB` | True 4K UHD (~**32×** over CPU) |
| **GR Black Hole** | `sim_blackhole.py --res 640x360 --orbit-frames 48` | 48-frame 360° flyby GIF | `9.53 s` | `1.16 Mrays/s` | `0.08 GB` | Swirling Keplerian disk + photon ring |

- Full `benchmark_all.py --mode medium` GPU suite completed in **`109.77 s`** (`~1.8 min`).

---

## 4. Calibrated Auto-Compute Heavy Profiles (~10 GB VRAM / ~10 Min Target)

Based on the measured throughput plateaus above (`~1570 Mcells/s` FDTD, `~177 MLUPS` LBM, `~2.6 Mrays/s` GR RK4), the `--mode heavy` presets in `benchmark_all.py` map directly to ~10-minute / ~8–10 GB VRAM workloads on an RTX 5070 Ti (and would require **5–8 hours on CPU**):

| Showcase | Heavy Command (`--mode heavy`) | Estimated Grid / Rays | Est. VRAM | Est. RTX 5070 Ti Time | Est. CPU Time | Compute Bottleneck |
| --- | --- | --- | --- | --- | --- | --- |
| **3D Metalens** | `sim_metalens.py --dx 0.022 --steps 6500` | `484×484×425` (`99.5 M` cells) | `~7.6 GB` | `~6.9 min` | `~4.3 hr` | 3D VRAM + memory bandwidth |
| **3D Fluid LBM** | `sim_fluid.py --dx 0.017 --steps 3600` | `706×353×141` (`35.1 M` cells) | `~8.1 GB` | `~11.9 min` | `~9.6 hr` | Heavy 3D VRAM (`~230 B/cell`) |
| **GR Black Hole** | `sim_blackhole.py --res 3840x2160 --spp 192` | `1.59 B` RK4 geodesics | `~0.3 GB` | `~10.2 min` | `~5.5 hr` | Pure FLOPS (linear multi-GPU) |

---

## 5. Key Takeaways for Auto-Compute Demos

1. **Clear, Dramatic GPU Value**: Even on the smallest `quick` preset, the GPU delivers **15× to 49×** raw solver speedup over a modern 16-thread Ryzen 7 9700X; on larger grids that spill CPU L3 cache, the speedup widens further.
2. **Three Distinct Hardware Bottlenecks**:
   - **3D Metalens** & **3D Fluid LBM** stress **GPU VRAM capacity + memory bandwidth** (impossible to scale on low-VRAM GPUs).
   - **GR Black Hole** stresses **FP32 FLOPS** and scales linearly across **multi-GPU / multi-node** workers with zero inter-node communication.
3. **Strict Quantitative Verification**: Every run automatically emits machine-readable JSON metrics (`FWHM` vs diffraction limit, Strouhal number $St$ vs Roshko curve, GR shadow radius vs $b_c = \frac{3\sqrt{3}}{2}r_s$) alongside high-contrast PNGs and GIF animations.
