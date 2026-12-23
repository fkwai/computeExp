"""Zero-matplotlib high-res visualization & GIF animation renderer (NumPy + PIL)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int = 14) -> ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    ):
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            pass
    return ImageFont.load_default()


# Smooth 6-stop Inferno colormap lookup table (256 x 3)
def _build_inferno_lut() -> np.ndarray:
    stops = np.array(
        [
            [0.00, 4, 3, 12],
            [0.22, 56, 12, 98],
            [0.45, 148, 38, 103],
            [0.68, 221, 81, 58],
            [0.86, 251, 164, 10],
            [1.00, 252, 255, 164],
        ],
        dtype=np.float64,
    )
    t = np.linspace(0.0, 1.0, 256)
    lut = np.zeros((256, 3), dtype=np.uint8)
    for c in range(3):
        lut[:, c] = np.clip(np.interp(t, stops[:, 0], stops[:, c + 1]), 0, 255).astype(np.uint8)
    return lut


def _build_rdbu_lut() -> np.ndarray:
    stops = np.array(
        [
            [0.00, 35, 130, 255],
            [0.25, 25, 65, 155],
            [0.50, 14, 16, 26],
            [0.75, 185, 65, 35],
            [1.00, 255, 215, 95],
        ],
        dtype=np.float64,
    )
    t = np.linspace(0.0, 1.0, 256)
    lut = np.zeros((256, 3), dtype=np.uint8)
    for c in range(3):
        lut[:, c] = np.clip(np.interp(t, stops[:, 0], stops[:, c + 1]), 0, 255).astype(np.uint8)
    return lut


INFERNO_LUT = _build_inferno_lut()
RDBU_LUT = _build_rdbu_lut()


def array_to_inferno(arr: np.ndarray, gamma: float = 0.52, vmax_pct: float = 99.6) -> Image.Image:
    """Map 2D non-negative intensity array to Inferno RGB Image."""
    vmax = float(np.percentile(arr, vmax_pct)) + 1e-30
    norm = np.clip(arr / vmax, 0.0, 1.0) ** gamma
    idx = np.clip((norm * 255.0).astype(np.int32), 0, 255)
    rgb = INFERNO_LUT[idx]
    return Image.fromarray(rgb, mode="RGB")


def array_to_rdbu(arr: np.ndarray, vmax_pct: float = 99.2) -> Image.Image:
    """Map signed 2D wave field to diverging Blue-Dark-Amber Image."""
    vmax = float(np.percentile(np.abs(arr), vmax_pct)) + 1e-30
    norm = 0.5 + 0.5 * np.clip(arr / vmax, -1.0, 1.0)
    idx = np.clip((norm * 255.0).astype(np.int32), 0, 255)
    rgb = RDBU_LUT[idx]
    return Image.fromarray(rgb, mode="RGB")


def rgb_arrays_to_image(rgb_list: List[np.ndarray], gamma: float = 0.55) -> Image.Image:
    """Combine 3 wavelength intensity arrays [R, G, B] into a true-color RGB Image."""
    if len(rgb_list) == 1:
        return array_to_inferno(rgb_list[0], gamma=gamma)
    h, w = rgb_list[0].shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for c in range(3):
        vmax = float(np.percentile(rgb_list[c], 99.7)) + 1e-30
        ch = np.clip(rgb_list[c] / vmax, 0.0, 1.0) ** gamma
        out[:, :, c] = np.clip(8 + 247 * ch, 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def render_curve_panel(
    width: int,
    height: int,
    x: np.ndarray,
    series: List[Tuple[str, np.ndarray, Tuple[int, int, int], str]],
    title: str,
    xlabel: str,
    ylabel: str,
    y_bounds: Optional[Tuple[float, float]] = None,
) -> Image.Image:
    """Render a clean dark-themed 2D line/scatter plot panel using PIL.

    series: list of (label, y_values, rgb_color, style['line'|'dash'|'dots'])
    """
    img = Image.new("RGB", (width, height), (15, 18, 28))
    draw = ImageDraw.Draw(img)
    f_title = _load_font(14)
    f_sm = _load_font(12)

    pad_l, pad_r, pad_t, pad_b = 56, 20, 34, 40
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    xmin, xmax = float(np.min(x)), float(np.max(x))
    if xmax <= xmin:
        xmax = xmin + 1.0
    if y_bounds is not None:
        ymin, ymax = y_bounds
    else:
        all_y = np.concatenate([s[1] for s in series])
        ymin = float(min(0.0, np.min(all_y)))
        ymax = float(np.max(all_y)) * 1.12 + 1e-12

    def to_px(xv: float, yv: float) -> Tuple[int, int]:
        px = pad_l + int(round((xv - xmin) / (xmax - xmin) * pw))
        py = pad_t + ph - int(round((yv - ymin) / (ymax - ymin) * ph))
        return px, max(pad_t, min(pad_t + ph, py))

    # Gridlines
    for k in range(5):
        gy = pad_t + int(round(k * ph / 4))
        draw.line([(pad_l, gy), (pad_l + pw, gy)], fill=(36, 42, 58), width=1)
        yv = ymax - k * (ymax - ymin) / 4
        draw.text((6, gy - 6), f"{yv:.2g}", fill=(160, 172, 194), font=f_sm)

    for k in range(5):
        gx = pad_l + int(round(k * pw / 4))
        draw.line([(gx, pad_t), (gx, pad_t + ph)], fill=(36, 42, 58), width=1)
        xv = xmin + k * (xmax - xmin) / 4
        draw.text((gx - 12, pad_t + ph + 6), f"{xv:.2g}", fill=(160, 172, 194), font=f_sm)

    # Axes box
    draw.rectangle([pad_l, pad_t, pad_l + pw, pad_t + ph], outline=(90, 104, 130), width=1)
    draw.text((pad_l, 8), title, fill=(235, 240, 250), font=f_title)
    draw.text((pad_l + pw // 2 - 50, height - 18), xlabel, fill=(175, 185, 205), font=f_sm)
    draw.text((6, pad_t - 18), ylabel, fill=(150, 165, 190), font=f_sm)

    # Series
    for label, yv, color, style in series:
        pts = [to_px(float(xi), float(yi)) for xi, yi in zip(x, yv)]
        if style == "dots":
            for px, py in pts:
                draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=color, outline=(255, 255, 255))
        elif style == "dash":
            for i in range(0, len(pts) - 1, 2):
                draw.line([pts[i], pts[i + 1]], fill=color, width=2)
        else:
            if len(pts) >= 2:
                draw.line(pts, fill=color, width=2)

    # Legend (top-right inside plot)
    lx = pad_l + pw - 165
    ly = pad_t + 8
    for idx, (label, _, color, style) in enumerate(series):
        yy = ly + idx * 18
        if style == "dots":
            draw.ellipse([lx + 4, yy + 3, lx + 12, yy + 11], fill=color)
        else:
            draw.line([(lx, yy + 7), (lx + 16, yy + 7)], fill=color, width=2)
        draw.text((lx + 22, yy), label, fill=(225, 232, 244), font=f_sm)

    return img


def _panel_with_header(img: Image.Image, title: str, target_size: Tuple[int, int]) -> Image.Image:
    w, h = target_size
    header_h = 28
    out = Image.new("RGB", (w, h + header_h), (15, 18, 28))
    draw = ImageDraw.Draw(out)
    draw.text((10, 6), title, fill=(232, 238, 248), font=_load_font(14))
    resized = img.resize((w, h), Image.Resampling.BILINEAR)
    out.paste(resized, (0, header_h))
    draw.rectangle([0, header_h, w - 1, h + header_h - 1], outline=(55, 65, 85), width=1)
    return out


def save_airy_figure(res: Dict[str, Any], out_path: Path) -> None:
    arr = res["arrays"]
    m = res["metrics"]
    xz_img = array_to_inferno(arr["xz_I"], gamma=0.50)
    det_img = array_to_inferno(arr["det_I"], gamma=0.45)

    p1 = _panel_with_header(xz_img, "x-z Diffraction Intensity |E|^2", (460, 290))
    p2 = _panel_with_header(det_img, f"Far-Field Airy Disk (z={m['z_prop_lam']:.1f} lam)", (300, 290))
    p3 = render_curve_panel(
        776, 250,
        arr["r_axis"],
        [
            ("Fraunhofer Airy", arr["cut_theory"], (100, 210, 255), "dash"),
            ("3D Yee-FDTD", arr["cut_fdtd"], (255, 185, 55), "line"),
        ],
        title=f"Airy Radial Verification  |  L2 err = {m['airy_l2_rel_err']*100:.2f}%  |  1st zero err = {m['first_zero_rel_err']*100:.2f}%",
        xlabel="r (wavelengths)",
        ylabel="I/I0",
        y_bounds=(0.0, 1.08),
    )

    canvas = Image.new("RGB", (808, 636), (10, 12, 20))
    draw = ImageDraw.Draw(canvas)
    banner = (
        f"AIRY  grid={'x'.join(map(str, res['grid']))}  ppw={res['ppw']:.1f}  "
        f"steps={res['steps']} (sc={res['sc']:.2f})  {res['elapsed_s']:.2f}s  "
        f"{res['throughput_mcells_s']:.0f} Mcells/s  VRAM={res['vram_gb']:.2f}GB"
    )
    draw.text((16, 12), banner, fill=(240, 244, 252), font=_load_font(14))
    canvas.paste(p1, (16, 42))
    canvas.paste(p2, (492, 42))
    canvas.paste(p3, (16, 372))
    canvas.save(out_path)


def save_fresnel_figure(res: Dict[str, Any], out_path: Path) -> None:
    arr = res["arrays"]
    m = res["metrics"]
    rgb_img = rgb_arrays_to_image(arr["rgb_xz_I"], gamma=0.52)
    wave_img = array_to_rdbu(arr["wave_xz"])

    p1 = _panel_with_header(rgb_img, "Fresnel Zone Plate: x-z RGB Chromatic Focusing", (460, 290))
    p2 = _panel_with_header(wave_img, "Wavefront Ex(x, z) [lam=1.0]", (300, 290))
    p3 = render_curve_panel(
        776, 250,
        arr["z_after"],
        [
            ("Rayleigh-Sommerfeld", arr["axis_theory"], (100, 210, 255), "dash"),
            ("3D Yee-FDTD (G)", arr["axis_fdtd"], (110, 240, 130), "line"),
        ],
        title=f"On-Axis Focus Verification  |  f_FDTD={np.round(m['f_fdtd_lam'],2).tolist()}  |  mean f err={m['mean_focal_rel_err']*100:.2f}%",
        xlabel="z after mask (wavelengths)",
        ylabel="I/Imax",
        y_bounds=(0.0, 1.12),
    )

    canvas = Image.new("RGB", (808, 636), (10, 12, 20))
    draw = ImageDraw.Draw(canvas)
    banner = (
        f"FRESNEL  grid={'x'.join(map(str, res['grid']))}  ppw={res['ppw']:.1f}  "
        f"steps={res['steps']} (sc={res['sc']:.2f})  {res['elapsed_s']:.2f}s  "
        f"{res['throughput_mcells_s']:.0f} Mcells/s  VRAM={res['vram_gb']:.2f}GB"
    )
    draw.text((16, 12), banner, fill=(240, 244, 252), font=_load_font(14))
    canvas.paste(p1, (16, 42))
    canvas.paste(p2, (492, 42))
    canvas.paste(p3, (16, 372))
    canvas.save(out_path)


def save_mie_figure(res: Dict[str, Any], out_path: Path) -> None:
    arr = res["arrays"]
    m = res["metrics"]
    xz_img = array_to_inferno(arr["xz_I"], gamma=0.50)
    wave_img = array_to_rdbu(arr["wave_xz"])

    # Preserve true circular aspect ratio for the microsphere
    h_raw, w_raw = arr["xz_I"].shape
    p1_h = 290
    p1_w = min(460, max(260, int(round(p1_h * (w_raw / h_raw)))))
    p2_w = 776 - 16 - p1_w

    def draw_sphere(im: Image.Image, target_w: int, target_h: int) -> Image.Image:
        out = im.resize((target_w, target_h), Image.Resampling.BILINEAR)
        d = ImageDraw.Draw(out)
        sx = target_w / w_raw
        sy = target_h / h_raw
        cz = arr["sphere_cz_rel"] * sx
        cx = arr["sphere_cx_rel"] * sy
        rx = arr["sphere_r_cells"] * sx
        ry = arr["sphere_r_cells"] * sy
        d.ellipse([cz - rx, cx - ry, cz + rx, cx + ry], outline=(245, 248, 255), width=2)
        return out

    p1_raw = draw_sphere(xz_img, p1_w, p1_h)
    p1 = _panel_with_header(p1_raw, f"Photonic Nanojet |E|^2 (peak={m['nanojet_peak_enhancement']:.1f}x, FWHM={m['nanojet_fwhm_lam']:.2f} lam)", (p1_w, p1_h))

    p2_raw = draw_sphere(wave_img, p2_w, p1_h)
    p2 = _panel_with_header(p2_raw, "Wavefront Ex(x, z)", (p2_w, p1_h))

    p3 = render_curve_panel(
        776, 250,
        arr["axis_z_lam"],
        [
            ("Axial |E|^2 / |E0|^2", arr["axis_I"], (255, 175, 45), "line"),
        ],
        title=(
            f"Mie Verification (x={m['size_parameter_x']:.2f}, n={m['n_refr']:.2f})  |  "
            f"Q_sca FDTD={m['Q_sca_fdtd']:.4f} vs Exact={m['Q_sca_theory']:.4f} "
            f"(err={m['Q_sca_rel_err']*100:.2f}%)"
        ),
        xlabel="z from sphere center (wavelengths)",
        ylabel="|E/E0|^2",
    )

    canvas = Image.new("RGB", (808, 636), (10, 12, 20))
    draw = ImageDraw.Draw(canvas)
    banner = (
        f"MIE  grid={'x'.join(map(str, res['grid']))}  ppw={res['ppw']:.1f}  "
        f"steps={res['steps']} (sc={res['sc']:.2f})  {res['elapsed_s']:.2f}s  "
        f"{res['throughput_mcells_s']:.0f} Mcells/s  VRAM={res['vram_gb']:.2f}GB"
    )
    draw.text((16, 12), banner, fill=(240, 244, 252), font=_load_font(14))
    canvas.paste(p1, (16, 42))
    canvas.paste(p2, (16 + p1_w + 16, 42))
    canvas.paste(p3, (16, 372))
    canvas.save(out_path)


def save_mie_sweep_figure(
    x_curve: np.ndarray,
    q_curve: np.ndarray,
    x_fdtd: np.ndarray,
    q_fdtd: np.ndarray,
    n_refr: float,
    mean_err: float,
    elapsed_s: float,
    out_path: Path,
) -> None:
    """Plot exact Mie Q_sca(x) resonance curve overlaid with multi-point FDTD results."""
    img = Image.new("RGB", (820, 420), (15, 18, 28))
    draw = ImageDraw.Draw(img)
    f_title = _load_font(14)
    f_sm = _load_font(12)

    pad_l, pad_r, pad_t, pad_b = 58, 24, 44, 46
    pw, ph = 820 - pad_l - pad_r, 420 - pad_t - pad_b
    xmin, xmax = float(np.min(x_curve)), float(np.max(x_curve))
    ymin, ymax = 0.0, float(max(np.max(q_curve), np.max(q_fdtd))) * 1.12

    def to_px(xv: float, yv: float) -> Tuple[int, int]:
        px = pad_l + int(round((xv - xmin) / (xmax - xmin) * pw))
        py = pad_t + ph - int(round((yv - ymin) / (ymax - ymin) * ph))
        return px, max(pad_t, min(pad_t + ph, py))

    for k in range(6):
        gy = pad_t + int(round(k * ph / 5))
        draw.line([(pad_l, gy), (pad_l + pw, gy)], fill=(36, 42, 58), width=1)
        draw.text((8, gy - 6), f"{ymax - k*(ymax-ymin)/5:.2f}", fill=(160, 172, 194), font=f_sm)
    for k in range(6):
        gx = pad_l + int(round(k * pw / 5))
        draw.line([(gx, pad_t), (gx, pad_t + ph)], fill=(36, 42, 58), width=1)
        draw.text((gx - 12, pad_t + ph + 8), f"{xmin + k*(xmax-xmin)/5:.1f}", fill=(160, 172, 194), font=f_sm)

    draw.rectangle([pad_l, pad_t, pad_l + pw, pad_t + ph], outline=(90, 104, 130), width=1)
    pts_curve = [to_px(float(xi), float(yi)) for xi, yi in zip(x_curve, q_curve)]
    draw.line(pts_curve, fill=(100, 210, 255), width=2)
    for xi, yi in zip(x_fdtd, q_fdtd):
        px, py = to_px(float(xi), float(yi))
        draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(255, 165, 45), outline=(255, 255, 255), width=1)

    draw.text(
        (pad_l, 12),
        f"MIE RESONANCE SWEEP (n={n_refr:.2f})  |  mean Q_sca err={mean_err*100:.2f}%  |  total={elapsed_s:.2f}s",
        fill=(240, 244, 252),
        font=f_title,
    )
    draw.text((pad_l + pw // 2 - 75, 420 - 20), "Size parameter x = 2*pi*R / lam", fill=(175, 185, 205), font=f_sm)
    img.save(out_path)


def save_wave_gif(frames: List[np.ndarray], out_path: Path, size: Tuple[int, int] = (480, 300), fps: int = 12) -> None:
    """Save list of 2D wave frames as a smooth looping animated GIF."""
    if not frames:
        return
    vmax = float(np.percentile(np.abs(frames[-1]), 99.2)) + 1e-30
    pil_frames = []
    for f in frames:
        norm = 0.5 + 0.5 * np.clip(f / vmax, -1.0, 1.0)
        idx = np.clip((norm * 255.0).astype(np.int32), 0, 255)
        im = Image.fromarray(RDBU_LUT[idx], mode="RGB").resize(size, Image.Resampling.BILINEAR)
        pil_frames.append(im)
    pil_frames[0].save(
        out_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=int(1000 / fps),
        loop=0,
    )
