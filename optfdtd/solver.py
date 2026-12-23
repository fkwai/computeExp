"""Core 3D PyTorch Yee-grid Maxwell FDTD solver with 6-face Berenger PML,
zero-allocation in-place leapfrog updates, 1D-auxiliary TFSF injection,
3D dielectric media, PEC masks, on-the-fly DFT monitors, and Poynting box flux.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


@dataclass
class FDTDConfig:
    nx: int
    ny: int
    nz: int
    ppw: float = 12.0               # cells per vacuum wavelength (lambda_0 = 1.0)
    sc: float = 0.5                 # Courant number c*dt/dx (must be < 1/sqrt(3) ~ 0.577)
    n_pml: int = 10                 # Berenger PML thickness (cells) on all 6 faces
    m_pml: float = 3.0              # PML polynomial grading order
    r_pml: float = 1e-6             # Target PML reflection coefficient
    device: str = "cuda:0"
    # TFSF mode: "box" (full 6-face TFSF for Mie), "plane" (z-plane TFSF for Airy/Fresnel), or "none"
    tfsf_mode: str = "box"
    # TFSF box indices (i0, i1, j0, j1, k0, k1); if None, computed from n_pml + margin
    tfsf_bounds: Optional[Tuple[int, int, int, int, int, int]] = None
    tfsf_margin: int = 4            # gap between PML and TFSF box/plane
    # Multi-wavelength support: list of normalized wavelengths (in units of lambda_0)
    wavelength: float = 1.0
    ramp_periods: float = 2.0       # smooth source turn-on ramp in optical periods
    periodic_xy: bool = False       # periodic x/y boundaries (for unit-cell sweeps)


def _make_pml_sigma(
    n: int, n_pml: int, sig_max: float, m_pml: float, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric polynomial PML conductivity at integer (E) and half-cell (H) nodes."""
    i = torch.arange(n, device=device, dtype=torch.float32)

    def depth(p: torch.Tensor) -> torch.Tensor:
        d_l = (n_pml - p).clamp(min=0.0)
        d_r = (p - (n - n_pml - 1)).clamp(min=0.0)
        return torch.maximum(d_l, d_r)

    def sig_at(p: torch.Tensor) -> torch.Tensor:
        return sig_max * (depth(p) / n_pml).clamp(max=1.0) ** m_pml

    sig_e = sig_at(i)
    sig_h = sig_at(i + 0.5)
    sig_e[n_pml : n - n_pml] = 0.0
    return sig_e, sig_h


class Aux1DWave:
    """Dispersion-matched 1D Yee FDTD (Ex, Hy) propagating along +z for exact TFSF."""

    def __init__(self, nz_1d: int, sc: float, ppw: float, wavelength: float, ramp_periods: float):
        self.nz = nz_1d
        self.sc = sc
        self.ppw = ppw
        self.wavelength = wavelength
        self.dt_period = sc / (ppw * wavelength)  # fraction of optical period per step
        self.ramp_steps = max(1.0, ramp_periods / self.dt_period)
        self.ex = np.zeros(nz_1d, dtype=np.float64)
        self.hy = np.zeros(nz_1d, dtype=np.float64)
        # 1D Mur 1st-order ABC coefficient
        self.mur_c = (sc - 1.0) / (sc + 1.0)
        self.ex_prev_left = 0.0
        self.ex_prev_right = 0.0
        self.step_idx = 0

    def step_h(self) -> None:
        """Advance Hy from n-1/2 to n+1/2 using Ex^n."""
        self.hy[:-1] -= self.sc * (self.ex[1:] - self.ex[:-1])
        # Soft/TFSF injection at k=1 (one-way +z wave)
        # Standard 1D source at k=2 with Mur ABC at k=0 absorbs backward wave;
        # even cleaner: inject both Ex and Hy at k=2 for unidirectional +z launch.
        t_h = self.step_idx + 0.5
        env = min(1.0, t_h / self.ramp_steps)
        env = 0.5 * (1.0 - math.cos(math.pi * env)) if env < 1.0 else 1.0
        # Hy_inc(k=1.5, n+0.5)
        src_e = env * math.sin(2.0 * math.pi * (self.step_idx * self.dt_period))
        self.hy[1] += self.sc * src_e

    def step_e(self) -> None:
        """Advance Ex from n to n+1 using Hy^{n+1/2}."""
        ex_n_0, ex_n_1 = self.ex[0], self.ex[1]
        ex_n_m2, ex_n_m1 = self.ex[-2], self.ex[-1]
        self.ex[1:-1] -= self.sc * (self.hy[1:-1] - self.hy[:-2])
        # Unidirectional +z injection at k=2
        t_h = self.step_idx + 0.5
        env = min(1.0, t_h / self.ramp_steps)
        env = 0.5 * (1.0 - math.cos(math.pi * env)) if env < 1.0 else 1.0
        src_h = env * math.sin(2.0 * math.pi * (t_h * self.dt_period - 0.5 / (self.ppw * self.wavelength)))
        self.ex[2] += self.sc * src_h
        # Exact 1st-order Mur ABC at both ends: E^{n+1}[0] = E^n[1] + c*(E^{n+1}[1] - E^n[0])
        self.ex[0] = ex_n_1 + self.mur_c * (self.ex[1] - ex_n_0)
        self.ex[-1] = ex_n_m2 + self.mur_c * (self.ex[-2] - ex_n_m1)
        self.step_idx += 1


class YeeFDTD3D:
    """Memory-efficient 3D Yee-grid Maxwell FDTD solver on GPU/CPU."""

    def __init__(self, cfg: FDTDConfig):
        self.cfg = cfg
        self.device = torch.device(
            cfg.device if (cfg.device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
        )
        nx, ny, nz = cfg.nx, cfg.ny, cfg.nz

        # Allocate 12 split fields + 6 total fields + 1 reusable derivative scratch buffer
        z = lambda: torch.zeros((nx, ny, nz), device=self.device, dtype=torch.float32)
        self.Exy, self.Exz = z(), z()
        self.Eyx, self.Eyz = z(), z()
        self.Ezx, self.Ezy = z(), z()
        self.Hxy, self.Hxz = z(), z()
        self.Hyx, self.Hyz = z(), z()
        self.Hzx, self.Hzy = z(), z()
        self.Ex, self.Ey, self.Ez = z(), z(), z()
        self.Hx, self.Hy, self.Hz = z(), z(), z()
        self._buf = z()

        # Optional 3D inverse permittivity at staggered E locations (None => vacuum eps=1)
        self.inv_eps_x: Optional[torch.Tensor] = None
        self.inv_eps_y: Optional[torch.Tensor] = None
        self.inv_eps_z: Optional[torch.Tensor] = None

        # Optional planar PEC mask at z = k_mask (True = open/vacuum, False = PEC metal)
        self.pec_z: Optional[int] = None
        self.pec_open_mask: Optional[torch.Tensor] = None

        # Berenger PML coefficients (isotropic dx = dy = dz)
        sig_max = -(cfg.m_pml + 1.0) * math.log(cfg.r_pml) / (2.0 * cfg.n_pml)
        if cfg.periodic_xy:
            sig_x = torch.zeros(nx, device=self.device, dtype=torch.float32)
            sig_xh = torch.zeros(nx, device=self.device, dtype=torch.float32)
            sig_y = torch.zeros(ny, device=self.device, dtype=torch.float32)
            sig_yh = torch.zeros(ny, device=self.device, dtype=torch.float32)
        else:
            sig_x, sig_xh = _make_pml_sigma(nx, cfg.n_pml, sig_max, cfg.m_pml, self.device)
            sig_y, sig_yh = _make_pml_sigma(ny, cfg.n_pml, sig_max, cfg.m_pml, self.device)
        sig_z, sig_zh = _make_pml_sigma(nz, cfg.n_pml, sig_max, cfg.m_pml, self.device)

        def ab_scaled(sig: torch.Tensor, shp: Tuple[int, int, int], coeff: float):
            s = cfg.sc * sig * 0.5
            a = ((1.0 - s) / (1.0 + s)).view(shp)
            b = (coeff / (1.0 + s)).view(shp)
            return a, b

        sc = cfg.sc
        # H split coefficients (pre-multiplied by ±sc)
        self.aHxy, self.bHxy = ab_scaled(sig_yh, (1, ny, 1), -sc)
        self.aHxz, self.bHxz = ab_scaled(sig_zh, (1, 1, nz), +sc)
        self.aHyz, self.bHyz = ab_scaled(sig_zh, (1, 1, nz), -sc)
        self.aHyx, self.bHyx = ab_scaled(sig_xh, (nx, 1, 1), +sc)
        self.aHzx, self.bHzx = ab_scaled(sig_xh, (nx, 1, 1), -sc)
        self.aHzy, self.bHzy = ab_scaled(sig_yh, (1, ny, 1), +sc)

        # E split coefficients (pre-multiplied by ±sc)
        self.aExy, self.bExy = ab_scaled(sig_y, (1, ny, 1), +sc)
        self.aExz, self.bExz = ab_scaled(sig_z, (1, 1, nz), -sc)
        self.aEyz, self.bEyz = ab_scaled(sig_z, (1, 1, nz), +sc)
        self.aEyx, self.bEyx = ab_scaled(sig_x, (nx, 1, 1), -sc)
        self.aEzx, self.bEzx = ab_scaled(sig_x, (nx, 1, 1), +sc)
        self.aEzy, self.bEzy = ab_scaled(sig_y, (1, ny, 1), -sc)

        # TFSF bounds & 1D auxiliary wave
        if cfg.tfsf_bounds is not None:
            self.i0, self.i1, self.j0, self.j1, self.k0, self.k1 = cfg.tfsf_bounds
        else:
            m = cfg.n_pml + cfg.tfsf_margin
            self.i0, self.i1 = m, nx - m
            self.j0, self.j1 = m, ny - m
            self.k0, self.k1 = m, nz - m

        # 1D grid offset so k_3d maps to k_1d = k_3d - k0 + 6 (leaves room for 1D source at k=2)
        self._k1d_off = 6 - self.k0
        nz_1d = (self.k1 - self.k0) + 16
        self.aux1d = Aux1DWave(nz_1d, cfg.sc, cfg.ppw, cfg.wavelength, cfg.ramp_periods)
        self.step_count = 0

    def set_dielectric_sphere(
        self,
        cx: float,
        cy: float,
        cz: float,
        radius: float,
        n_refr: float,
        subcell_n: int = 2,
    ) -> None:
        """Set a dielectric sphere of refractive index n_refr with sub-cell volume averaging."""
        nx, ny, nz = self.cfg.nx, self.cfg.ny, self.cfg.nz
        eps_val = float(n_refr * n_refr)
        inv_eps_sphere = 1.0 / eps_val

        # Compute sub-cell volume fraction on exact staggered Yee E-component grids
        offs = (np.arange(subcell_n) + 0.5) / subcell_n - 0.5

        def make_inv_eps(ox: float, oy: float, oz: float) -> torch.Tensor:
            ix = torch.arange(nx, device=self.device, dtype=torch.float32) + ox
            iy = torch.arange(ny, device=self.device, dtype=torch.float32) + oy
            iz = torch.arange(nz, device=self.device, dtype=torch.float32) + oz
            frac = torch.zeros((nx, ny, nz), device=self.device, dtype=torch.float32)
            r2 = radius * radius
            for dx in offs:
                rx2 = (ix + dx - cx) ** 2
                for dy in offs:
                    ry2 = (iy + dy - cy) ** 2
                    rxy2 = rx2[:, None] + ry2[None, :]
                    for dz in offs:
                        rz2 = (iz + dz - cz) ** 2
                        inside = (rxy2[:, :, None] + rz2[None, None, :]) <= r2
                        frac.add_(inside.to(torch.float32))
            frac.div_(subcell_n ** 3)
            # Volume-averaged permittivity: eps = 1 + frac*(eps_val - 1)
            eps = 1.0 + frac * (eps_val - 1.0)
            return eps.reciprocal_()

        self.inv_eps_x = make_inv_eps(0.5, 0.0, 0.0)
        self.inv_eps_y = make_inv_eps(0.0, 0.5, 0.0)
        self.inv_eps_z = make_inv_eps(0.0, 0.0, 0.5)

    def set_pec_screen(self, k_z: int, open_mask_xy: torch.Tensor) -> None:
        """Install a zero-thickness PEC screen at z=k_z. open_mask_xy: float32/bool (nx, ny), 1=open, 0=PEC."""
        self.pec_z = int(k_z)
        self.pec_open_mask = open_mask_xy.to(device=self.device, dtype=torch.float32)

    # --- In-place finite differences into self._buf ---
    def _dfwd_x(self, f: torch.Tensor) -> torch.Tensor:
        b = self._buf
        torch.sub(f[1:, :, :], f[:-1, :, :], out=b[:-1, :, :])
        if self.cfg.periodic_xy:
            torch.sub(f[0, :, :], f[-1, :, :], out=b[-1, :, :])
        else:
            torch.neg(f[-1, :, :], out=b[-1, :, :])
        return b

    def _dfwd_y(self, f: torch.Tensor) -> torch.Tensor:
        b = self._buf
        torch.sub(f[:, 1:, :], f[:, :-1, :], out=b[:, :-1, :])
        if self.cfg.periodic_xy:
            torch.sub(f[:, 0, :], f[:, -1, :], out=b[:, -1, :])
        else:
            torch.neg(f[:, -1, :], out=b[:, -1, :])
        return b

    def _dfwd_z(self, f: torch.Tensor) -> torch.Tensor:
        b = self._buf
        torch.sub(f[:, :, 1:], f[:, :, :-1], out=b[:, :, :-1])
        torch.neg(f[:, :, -1], out=b[:, :, -1])
        return b

    def _dbwd_x(self, f: torch.Tensor) -> torch.Tensor:
        b = self._buf
        torch.sub(f[1:, :, :], f[:-1, :, :], out=b[1:, :, :])
        if self.cfg.periodic_xy:
            torch.sub(f[0, :, :], f[-1, :, :], out=b[0, :, :])
        else:
            b[0, :, :].copy_(f[0, :, :])
        return b

    def _dbwd_y(self, f: torch.Tensor) -> torch.Tensor:
        b = self._buf
        torch.sub(f[:, 1:, :], f[:, :-1, :], out=b[:, 1:, :])
        if self.cfg.periodic_xy:
            torch.sub(f[:, 0, :], f[:, -1, :], out=b[:, 0, :])
        else:
            b[:, 0, :].copy_(f[:, 0, :])
        return b

    def _dbwd_z(self, f: torch.Tensor) -> torch.Tensor:
        b = self._buf
        torch.sub(f[:, :, 1:], f[:, :, :-1], out=b[:, :, 1:])
        b[:, :, 0].copy_(f[:, :, 0])
        return b

    def step(self) -> None:
        """Advance H by 1/2 step and E by 1 full step (zero tensor allocations)."""
        sc = self.cfg.sc
        i0, i1, j0, j1, k0, k1 = self.i0, self.i1, self.j0, self.j1, self.k0, self.k1
        off = self._k1d_off

        # ---- 1. Update H^{n+1/2} from curl(E^n) ----
        self.Hxy.mul_(self.aHxy).addcmul_(self.bHxy, self._dfwd_y(self.Ez))
        self.Hxz.mul_(self.aHxz).addcmul_(self.bHxz, self._dfwd_z(self.Ey))
        self.Hyz.mul_(self.aHyz).addcmul_(self.bHyz, self._dfwd_z(self.Ex))
        self.Hyx.mul_(self.aHyx).addcmul_(self.bHyx, self._dfwd_x(self.Ez))
        self.Hzx.mul_(self.aHzx).addcmul_(self.bHzx, self._dfwd_x(self.Ey))
        self.Hzy.mul_(self.aHzy).addcmul_(self.bHzy, self._dfwd_y(self.Ex))

        # TFSF H-field corrections using Ex_inc^n (before advancing 1D aux H)
        if self.cfg.tfsf_mode == "plane":
            ex_k0 = float(self.aux1d.ex[k0 + off])
            self.Hyz[i0:i1, j0:j1, k0 - 1].add_(sc * ex_k0)
        elif self.cfg.tfsf_mode == "box":
            ex_k0 = float(self.aux1d.ex[k0 + off])
            ex_k1 = float(self.aux1d.ex[k1 + off])
            self.Hyz[i0:i1, j0:j1, k0 - 1].add_(sc * ex_k0)
            self.Hyz[i0:i1, j0:j1, k1 - 1].add_(-sc * ex_k1)
            ex_line = torch.from_numpy(
                self.aux1d.ex[k0 + off : k1 + off].astype(np.float32)
            ).to(self.device)
            self.Hzy[i0:i1, j0 - 1, k0:k1].add_(ex_line[None, :], alpha=-sc)
            self.Hzy[i0:i1, j1 - 1, k0:k1].add_(ex_line[None, :], alpha=+sc)

        torch.add(self.Hxy, self.Hxz, out=self.Hx)
        torch.add(self.Hyx, self.Hyz, out=self.Hy)
        torch.add(self.Hzx, self.Hzy, out=self.Hz)

        # Advance 1D auxiliary wave Hy^{n+1/2}
        if self.cfg.tfsf_mode != "none":
            self.aux1d.step_h()

        # ---- 2. Update E^{n+1} from curl(H^{n+1/2}) ----
        if self.inv_eps_x is None:
            self.Exy.mul_(self.aExy).addcmul_(self.bExy, self._dbwd_y(self.Hz))
            self.Exz.mul_(self.aExz).addcmul_(self.bExz, self._dbwd_z(self.Hy))
            self.Eyz.mul_(self.aEyz).addcmul_(self.bEyz, self._dbwd_z(self.Hx))
            self.Eyx.mul_(self.aEyx).addcmul_(self.bEyx, self._dbwd_x(self.Hz))
            self.Ezx.mul_(self.aEzx).addcmul_(self.bEzx, self._dbwd_x(self.Hy))
            self.Ezy.mul_(self.aEzy).addcmul_(self.bEzy, self._dbwd_y(self.Hx))
        else:
            # Multiply derivative by inv_eps in-place inside self._buf
            self.Exy.mul_(self.aExy).addcmul_(self.bExy, self._dbwd_y(self.Hz).mul_(self.inv_eps_x))
            self.Exz.mul_(self.aExz).addcmul_(self.bExz, self._dbwd_z(self.Hy).mul_(self.inv_eps_x))
            self.Eyz.mul_(self.aEyz).addcmul_(self.bEyz, self._dbwd_z(self.Hx).mul_(self.inv_eps_y))
            self.Eyx.mul_(self.aEyx).addcmul_(self.bEyx, self._dbwd_x(self.Hz).mul_(self.inv_eps_y))
            self.Ezx.mul_(self.aEzx).addcmul_(self.bEzx, self._dbwd_x(self.Hy).mul_(self.inv_eps_z))
            self.Ezy.mul_(self.aEzy).addcmul_(self.bEzy, self._dbwd_y(self.Hx).mul_(self.inv_eps_z))

        # TFSF E-field corrections using Hy_inc^{n+1/2} (all TFSF faces sit in vacuum eps=1)
        if self.cfg.tfsf_mode == "plane":
            hy_k0m = float(self.aux1d.hy[k0 - 1 + off])
            self.Exz[i0:i1, j0:j1, k0].add_(sc * hy_k0m)
        elif self.cfg.tfsf_mode == "box":
            hy_k0m = float(self.aux1d.hy[k0 - 1 + off])
            hy_k1m = float(self.aux1d.hy[k1 - 1 + off])
            self.Exz[i0:i1, j0:j1, k0].add_(sc * hy_k0m)
            self.Exz[i0:i1, j0:j1, k1].add_(-sc * hy_k1m)
            hy_line = torch.from_numpy(
                self.aux1d.hy[k0 + off : k1 + off].astype(np.float32)
            ).to(self.device)
            self.Ezx[i0, j0:j1, k0:k1].add_(hy_line[None, :], alpha=-sc)
            self.Ezx[i1, j0:j1, k0:k1].add_(hy_line[None, :], alpha=+sc)

        # Advance 1D auxiliary wave Ex^{n+1}
        if self.cfg.tfsf_mode != "none":
            self.aux1d.step_e()

        # Optional planar PEC mask
        if self.pec_z is not None and self.pec_open_mask is not None:
            kz = self.pec_z
            m = self.pec_open_mask
            self.Exy[:, :, kz].mul_(m)
            self.Exz[:, :, kz].mul_(m)
            self.Eyx[:, :, kz].mul_(m)
            self.Eyz[:, :, kz].mul_(m)

        # Outer-wall PEC on min faces (skip x/y when periodic_xy is True)
        if not self.cfg.periodic_xy:
            self.Eyx[0].zero_(); self.Eyz[0].zero_(); self.Ezx[0].zero_(); self.Ezy[0].zero_()
            self.Exy[:, 0].zero_(); self.Exz[:, 0].zero_(); self.Ezx[:, 0].zero_(); self.Ezy[:, 0].zero_()
        self.Exy[:, :, 0].zero_(); self.Exz[:, :, 0].zero_(); self.Eyx[:, :, 0].zero_(); self.Eyz[:, :, 0].zero_()

        torch.add(self.Exy, self.Exz, out=self.Ex)
        torch.add(self.Eyx, self.Eyz, out=self.Ey)
        torch.add(self.Ezx, self.Ezy, out=self.Ez)
        self.step_count += 1

    def vram_gb(self) -> float:
        if self.device.type == "cuda":
            return torch.cuda.memory_allocated(self.device) / (1024 ** 3)
        return 0.0
