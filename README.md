# computationExp — GPU Physics Showcase & Compute Scaling Suite

A self-contained PyTorch GPU scientific-computing showcase (zero SciPy / zero Matplotlib) with strict analytical ground-truth verification and direct grid/resolution scaling from seconds to **10 GB+ VRAM / 10+ minutes**.

## Showcases

| Script | Physics | Compute Profile | Verification Ground Truth |
| --- | --- | --- | --- |
| `run_case.py --case airy` | 3D Pinhole Diffraction (Yee-FDTD) | Memory-bandwidth bound | Non-paraxial Fraunhofer Airy disk |
| `run_case.py --case fresnel` | 3D Fresnel Zone Plate RGB Focusing | Memory-bandwidth + multi-λ | Rayleigh-Sommerfeld axial focus |
| `run_case.py --case mie` | 3D Dielectric Microsphere & Nanojet | Memory-bandwidth + multi-GPU sweep | Exact Bohren-Huffman Mie $Q_{\text{sca}}(x,n)$ |
| `sim_metalens.py` | 3D $\text{TiO}_2$ Nanopillar Metalens (Unit-cell lib + Full-wave FDTD) | Memory-bandwidth + fine geometry | Design focal length & diffraction-limit FWHM |
| `sim_fluid.py` | 3D D3Q19 Lattice-Boltzmann Kármán Vortex Street | Heavy VRAM (`152 B/cell`) | Roshko Strouhal number $St(Re)$ |
| `sim_blackhole.py` | General Relativistic Schwarzschild Black Hole (RK4 Geodesics) | Pure FLOPS + linear multi-GPU | Exact GR shadow radius $b_c = \frac{3\sqrt{3}}{2}r_s$ |

## Quick Commands

```bash
cd /home/kuai/work/git/computationExp
PY=/home/kuai/venv/llm/bin/python

# 1. Optical Yee-FDTD (Airy / Fresnel RGB / Mie)
$PY run_case.py --case all --ppw 12 --gif
$PY run_case.py --case mie --grid 180x180x228 --steps 2200 --radius-lam 2.5

# 2. 3D Metalens (quick vs ~10GB VRAM heavy)
$PY sim_metalens.py --grid 160 --gif
$PY sim_metalens.py --grid 450x450x500

# 3. 3D Fluid LBM Karman Vortex Street (quick vs ~10GB VRAM heavy)
$PY sim_fluid.py --grid 160x80x32 --steps 4500 --gif
$PY sim_fluid.py --grid 640x320x320 --steps 8000

# 4. General Relativistic Black Hole Ray Tracing (quick vs 4K heavy / orbit GIF)
$PY sim_blackhole.py --res 960x540 --spp 2
$PY sim_blackhole.py --res 3840x2160 --spp 32
$PY sim_blackhole.py --res 640x360 --orbit-frames 36
```
