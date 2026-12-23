#!/usr/bin/env python3
"""GPU-accelerated General Relativistic Black Hole Gravitational Lensing
(Schwarzschild 3D Null Geodesic RK4 Ray Tracer — Interstellar style).

Physics & Exact GR Verification:
  - Integrates d^2 r / d lambda^2 = -1.5 * r_s * h^2 * r / |r|^5 via 4th-order Runge-Kutta
  - Renders relativistic Doppler-beamed accretion disk + photon ring + gravitationally lensed starfield
  - Verifies numerical shadow radius against exact GR critical impact parameter:
      b_c = (3 * sqrt(3) / 2) * r_s  ->  sin(theta_shadow) = (b_c / r_cam) * sqrt(1 - r_s / r_cam)

Examples:
  python sim_blackhole.py --res 960x540 --spp 2
  python sim_blackhole.py --res 3840x2160 --spp 32       # 4K heavy GPU compute
  python sim_blackhole.py --res 640x360 --orbit-frames 36 # Animated flyby GIF
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw

from optfdtd.viz import _load_font


def _parse_res(spec: str) -> Tuple[int, int]:
    parts = [int(p) for p in spec.lower().replace(",", "x").split("x") if p.strip()]
    if len(parts) == 2:
        return (parts[0], parts[1])
    raise ValueError(f"Invalid --res '{spec}': expected WxH (e.g. 1280x720)")


def _rk4_accel(pos: torch.Tensor, h2: torch.Tensor, rs: float) -> torch.Tensor:
    r2 = (pos * pos).sum(dim=-1, keepdim=True).clamp(min=1e-6)
    r5 = r2 * r2 * torch.sqrt(r2)
    return (-1.5 * rs) * h2 * pos / r5


def _disk_color_and_alpha(
    hit_pos: torch.Tensor,
    ray_dir: torch.Tensor,
    r_inner: float,
    r_outer: float,
    rs: float,
    time_phase: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute relativistic Doppler-beamed accretion disk RGB + opacity."""
    x = hit_pos[..., 0]
    z = hit_pos[..., 2]
    r = torch.sqrt(x * x + z * z).clamp(min=1e-6)
    # Keplerian differential rotation omega(r) ~ r^(-3/2) makes inner plasma swirl faster
    omega = (r_inner / r) ** 1.5
    phi = torch.atan2(z, x) - time_phase * omega

    # Radial temperature profile (peaks near ISCO, tapers smoothly at edges)
    t_norm = ((r - r_inner) / (r_outer - r_inner)).clamp(0.0, 1.0)
    radial_env = (torch.sin(math.pi * (t_norm ** 0.55)) ** 1.2) * ((r_inner / r) ** 1.35)

    # Multi-octave swirling plasma filaments (spiral shear)
    spiral1 = 0.5 + 0.5 * torch.sin(3.0 * phi + 7.5 * torch.log(r / r_inner + 0.2) + 2.2 * r)
    spiral2 = 0.5 + 0.5 * torch.sin(7.0 * phi - 12.0 * torch.log(r / r_inner + 0.1) + 4.5 * r)
    spiral3 = 0.5 + 0.5 * torch.cos(13.0 * phi + 18.0 * torch.sqrt(r))
    rings = 0.55 + 0.45 * (0.55 * spiral1 + 0.30 * spiral2 + 0.15 * spiral3)

    # Keplerian orbital speed v/c = sqrt(rs / (2 * r)) in equatorial plane (tangent: (-z/r, 0, x/r))
    v_mag = torch.sqrt((0.5 * rs / r).clamp(max=0.45))
    vx = -v_mag * (z / r)
    vz = v_mag * (x / r)
    # Ray direction goes from camera toward disk -> photon travel direction to camera is -ray_dir
    cos_ang = -(vx * ray_dir[..., 0] + vz * ray_dir[..., 2])
    gamma = 1.0 / torch.sqrt((1.0 - v_mag * v_mag).clamp(min=0.1))
    doppler = 1.0 / (gamma * (1.0 - cos_ang).clamp(min=0.25))
    # Relativistic intensity beaming ~ g^3 + gravitational redshift sqrt(1 - rs/r)
    g_tot = doppler * torch.sqrt((1.0 - rs / r).clamp(min=0.05))
    intensity = radial_env * rings * (g_tot ** 2.6) * 2.4

    # Blackbody-like color shifted by Doppler factor g_tot (hot approaching=blue-white, receding=deep orange-red)
    temp = (0.35 + 0.95 * (1.0 - t_norm) * g_tot).clamp(0.05, 2.2)
    red = (1.15 * temp).clamp(0.0, 2.5)
    green = (0.62 * (temp ** 1.45)).clamp(0.0, 2.2)
    blue = (0.28 * (temp ** 2.35)).clamp(0.0, 2.2)
    rgb = torch.stack([red, green, blue], dim=-1) * intensity[..., None]
    alpha = (radial_env * rings * 1.35).clamp(0.0, 0.92)
    return rgb, alpha


def _starfield_bg(ray_dir: torch.Tensor) -> torch.Tensor:
    """Procedural deep-space starfield + subtle Milky Way band on the celestial sphere."""
    d = ray_dir / torch.linalg.norm(ray_dir, dim=-1, keepdim=True).clamp(min=1e-8)
    dx, dy, dz = d[..., 0], d[..., 1], d[..., 2]

    # Subtle galactic band tilted across the sky
    band = torch.exp(-((dy * 0.85 + dx * 0.35) * 4.5) ** 2)
    neb = 0.5 + 0.5 * torch.sin(5.0 * dx + 3.0 * dz) * torch.cos(4.0 * dy - 6.0 * dz)
    bg_r = 0.012 + 0.030 * band * neb
    bg_g = 0.016 + 0.036 * band * neb
    bg_b = 0.028 + 0.065 * band * (0.6 + 0.4 * neb)

    # Crisp hash-based point stars on quantized spherical cells
    theta = torch.acos(dy.clamp(-1.0, 1.0))
    phi = torch.atan2(dz, dx)
    u = torch.floor(phi * 140.0)
    v = torch.floor(theta * 140.0)
    h = torch.sin(u * 12.9898 + v * 78.233) * 43758.5453
    h = h - torch.floor(h)
    fu = (phi * 140.0) - u - 0.5
    fv = (theta * 140.0) - v - 0.5
    dist2 = fu * fu + fv * fv
    star = (h > 0.985).to(torch.float32) * torch.exp(-dist2 * 38.0) * ((h - 0.985) / 0.015) * 1.6

    return torch.stack([bg_r + star * 0.95, bg_g + star * 0.97, bg_b + star * 1.05], dim=-1)


def render_blackhole_frame(
    width: int,
    height: int,
    spp: int = 2,
    rk_steps: int = 420,
    cam_dist: float = 18.0,
    cam_elev_deg: float = 11.0,
    cam_azim_deg: float = 0.0,
    fov_deg: float = 42.0,
    time_phase: float = 0.0,
    device: str = "cuda:0",
    chunk_pixels: int = 262144,
) -> Dict[str, Any]:
    """Render one Schwarzschild black hole frame and measure exact shadow angular radius."""
    dev = torch.device(device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    rs = 1.0
    r_inner = 2.6 * rs
    r_outer = 9.5 * rs
    h_step = 0.14  # RK4 affine step size

    elev = math.radians(cam_elev_deg)
    azim = math.radians(cam_azim_deg)
    cam_pos = torch.tensor(
        [
            cam_dist * math.cos(elev) * math.sin(azim),
            cam_dist * math.sin(elev),
            cam_dist * math.cos(elev) * math.cos(azim),
        ],
        device=dev,
        dtype=torch.float32,
    )
    forward = -cam_pos / torch.linalg.norm(cam_pos)
    world_up = torch.tensor([0.0, 1.0, 0.0], device=dev, dtype=torch.float32)
    right = torch.linalg.cross(forward, world_up)
    right = right / torch.linalg.norm(right)
    up = torch.linalg.cross(right, forward)

    aspect = width / height
    half_h = math.tan(0.5 * math.radians(fov_deg))
    half_w = half_h * aspect

    total_pixels = width * height
    accum_rgb = torch.zeros((total_pixels, 3), device=dev, dtype=torch.float32)
    captured_mask = torch.zeros(total_pixels, device=dev, dtype=torch.float32)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()

    # Build pixel coordinates once
    py_all = torch.arange(height, device=dev, dtype=torch.float32)
    px_all = torch.arange(width, device=dev, dtype=torch.float32)
    gy, gx = torch.meshgrid(py_all, px_all, indexing="ij")
    gx_flat = gx.reshape(-1)
    gy_flat = gy.reshape(-1)

    for s in range(spp):
        # Deterministic sub-pixel jitter for anti-aliasing
        jx = ((s + 0.5) / spp) if spp > 1 else 0.5
        jy = (((s * 0.6180339887) % 1.0)) if spp > 1 else 0.5

        for start in range(0, total_pixels, chunk_pixels):
            end = min(total_pixels, start + chunk_pixels)
            u = (2.0 * (gx_flat[start:end] + jx) / width - 1.0) * half_w
            v = (1.0 - 2.0 * (gy_flat[start:end] + jy) / height) * half_h

            ray_dir = forward[None] + u[:, None] * right[None] + v[:, None] * up[None]
            ray_dir = ray_dir / torch.linalg.norm(ray_dir, dim=-1, keepdim=True)

            pos = cam_pos[None].expand(end - start, 3).clone()
            vel = ray_dir.clone()
            h_vec = torch.linalg.cross(pos, vel, dim=-1)
            h2 = (h_vec * h_vec).sum(dim=-1, keepdim=True)

            color = torch.zeros_like(pos)
            trans = torch.ones((end - start, 1), device=dev, dtype=torch.float32)
            alive = torch.ones(end - start, device=dev, dtype=torch.bool)
            captured = torch.zeros(end - start, device=dev, dtype=torch.bool)

            for _ in range(rk_steps):
                # Adaptive step: smaller near the photon sphere for crisp Einstein ring
                r_cur = torch.linalg.norm(pos, dim=-1, keepdim=True)
                dt = (h_step * (r_cur / 3.0).clamp(min=0.35, max=2.8))

                # RK4 integration
                k1_r = vel
                k1_v = _rk4_accel(pos, h2, rs)

                p2 = pos + 0.5 * dt * k1_r
                v2 = vel + 0.5 * dt * k1_v
                k2_r = v2
                k2_v = _rk4_accel(p2, h2, rs)

                p3 = pos + 0.5 * dt * k2_r
                v3 = vel + 0.5 * dt * k2_v
                k3_r = v3
                k3_v = _rk4_accel(p3, h2, rs)

                p4 = pos + dt * k3_r
                v4 = vel + dt * k3_v
                k4_r = v4
                k4_v = _rk4_accel(p4, h2, rs)

                new_pos = pos + (dt / 6.0) * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r)
                new_vel = vel + (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)

                # Detect equatorial plane (y = 0) crossing for accretion disk
                y0 = pos[:, 1]
                y1 = new_pos[:, 1]
                crossed = alive & ((y0 * y1) <= 0.0) & (torch.abs(y1 - y0) > 1e-8)
                if torch.any(crossed):
                    idx = torch.where(crossed)[0]
                    frac = (-y0[idx] / (y1[idx] - y0[idx])).clamp(0.0, 1.0)
                    hit_p = pos[idx] + frac[:, None] * (new_pos[idx] - pos[idx])
                    r_hit = torch.sqrt(hit_p[:, 0] ** 2 + hit_p[:, 2] ** 2)
                    in_disk = (r_hit >= r_inner) & (r_hit <= r_outer)
                    if torch.any(in_disk):
                        d_idx = idx[in_disk]
                        d_rgb, d_alpha = _disk_color_and_alpha(
                            hit_p[in_disk], new_vel[d_idx], r_inner, r_outer, rs, time_phase=time_phase
                        )
                        color[d_idx] += trans[d_idx] * d_rgb
                        trans[d_idx] *= (1.0 - d_alpha[:, None])

                # Check event horizon capture (r <= rs * 1.01) or escape (r > cam_dist * 2.2)
                r_new = torch.linalg.norm(new_pos, dim=-1)
                hit_bh = alive & (r_new <= 1.01 * rs)
                captured |= hit_bh
                escaped = alive & (r_new > cam_dist * 2.2)

                pos = torch.where(alive[:, None], new_pos, pos)
                vel = torch.where(alive[:, None], new_vel, vel)
                alive = alive & (~hit_bh) & (~escaped) & (trans[:, 0] > 0.01)

                if not torch.any(alive):
                    break

            # Add gravitationally lensed starfield for rays that escaped the black hole
            bg = _starfield_bg(vel)
            bg_mask = (~captured).to(torch.float32)[:, None]
            color += trans * bg * bg_mask

            accum_rgb[start:end] += color
            captured_mask[start:end] += captured.to(torch.float32)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = time.perf_counter() - t0
    vram_gb = (torch.cuda.max_memory_allocated(dev) / (1024 ** 3)) if dev.type == "cuda" else 0.0

    rgb = (accum_rgb / spp).reshape(height, width, 3)
    # ACES-like filmic tone mapping + gamma 2.2
    rgb = (rgb * (2.51 * rgb + 0.03)) / (rgb * (2.43 * rgb + 0.59) + 0.14)
    rgb = rgb.clamp(0.0, 1.0).pow(1.0 / 2.2)
    img_np = (rgb * 255.0).to(torch.uint8).cpu().numpy()

    # Exact GR Shadow Radius Verification
    # Critical impact parameter b_c = 3*sqrt(3)/2 * r_s
    # Exact apparent angular radius at r_cam: sin(theta_s) = (b_c / r_cam) * sqrt(1 - r_s / r_cam)
    bc = 1.5 * math.sqrt(3.0) * rs
    sin_th_theory = (bc / cam_dist) * math.sqrt(1.0 - rs / cam_dist)
    theta_theory_rad = math.asin(sin_th_theory)
    # In screen space, pixel radius = (tan(theta) / half_h) * (height / 2)
    shadow_r_theory_px = (math.tan(theta_theory_rad) / half_h) * (0.5 * height)
    shadow_area_px = float((captured_mask / spp).sum().item())
    shadow_r_meas_px = math.sqrt(shadow_area_px / math.pi)
    shadow_rel_err = abs(shadow_r_meas_px - shadow_r_theory_px) / shadow_r_theory_px

    total_rays = total_pixels * spp
    return {
        "case": "blackhole",
        "device": str(dev),
        "res": [width, height],
        "spp": spp,
        "rk_steps": rk_steps,
        "total_rays": total_rays,
        "elapsed_s": elapsed,
        "mrays_s": total_rays / (elapsed * 1e6),
        "vram_gb": vram_gb,
        "metrics": {
            "cam_dist_rs": cam_dist,
            "b_crit_theory_rs": bc,
            "shadow_radius_meas_px": shadow_r_meas_px,
            "shadow_radius_theory_px": shadow_r_theory_px,
            "shadow_radius_rel_err": shadow_rel_err,
        },
        "image": img_np,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="General Relativistic Schwarzschild Black Hole RK4 Ray Tracer")
    ap.add_argument("--res", type=str, default="960x540", help="Output resolution WxH (e.g. 960x540, 1920x1080, 3840x2160)")
    ap.add_argument("--spp", type=int, default=2, help="Samples per pixel (anti-aliasing & compute scaling)")
    ap.add_argument("--rk-steps", type=int, default=420, help="Max RK4 geodesic integration steps")
    ap.add_argument("--orbit-frames", type=int, default=0, help="If >0, render animated flyby GIF with N frames")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()

    w, h = _parse_res(args.res)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    res = render_blackhole_frame(width=w, height=h, spp=args.spp, rk_steps=args.rk_steps, device=args.device)
    m = res["metrics"]

    # Stamp compact telemetry HUD at top-left
    img = Image.fromarray(res["image"], mode="RGB")
    draw = ImageDraw.Draw(img)
    hud = (
        f"GR SCHWARZSCHILD BLACK HOLE  {w}x{h}  SPP={args.spp}  {res['elapsed_s']:.2f}s  "
        f"Shadow R={m['shadow_radius_meas_px']:.2f}px vs GR={m['shadow_radius_theory_px']:.2f}px "
        f"(err={m['shadow_radius_rel_err']*100:.2f}%)"
    )
    draw.rectangle([10, 10, min(w - 10, 18 + len(hud) * 8), 34], fill=(8, 10, 18))
    draw.text((16, 14), hud, fill=(235, 242, 255), font=_load_font(13))

    fig_path = out_dir / f"blackhole_{w}x{h}_spp{args.spp}.png"
    img.save(fig_path)
    print(
        f"[blackhole] res={w}x{h} spp={args.spp} | {res['elapsed_s']:.2f}s "
        f"({res['mrays_s']:.2f} Mrays/s, VRAM={res['vram_gb']:.2f}GB) | "
        f"shadow R={m['shadow_radius_meas_px']:.2f} vs GR={m['shadow_radius_theory_px']:.2f} "
        f"(err={m['shadow_radius_rel_err']*100:.2f}%) -> {fig_path}"
    )

    summary = {k: v for k, v in res.items() if k != "image"}
    (out_dir / f"blackhole_{w}x{h}_spp{args.spp}.json").write_text(json.dumps(summary, indent=2))

    if args.orbit_frames > 0:
        frames = []
        t_gif = time.perf_counter()
        for f_idx in range(args.orbit_frames):
            az = 360.0 * f_idx / args.orbit_frames
            el = 10.0 + 12.0 * math.sin(2.0 * math.pi * f_idx / args.orbit_frames)
            t_ph = 2.0 * math.pi * f_idx / args.orbit_frames
            fr = render_blackhole_frame(
                width=w, height=h, spp=1, rk_steps=args.rk_steps,
                cam_elev_deg=el, cam_azim_deg=az, time_phase=t_ph, device=args.device,
            )
            frames.append(Image.fromarray(fr["image"], mode="RGB"))
        gif_path = out_dir / f"blackhole_{w}x{h}_orbit.gif"
        frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=70, loop=0)
        print(f"  saved {args.orbit_frames}-frame orbit GIF in {time.perf_counter()-t_gif:.2f}s -> {gif_path}")


if __name__ == "__main__":
    main()
