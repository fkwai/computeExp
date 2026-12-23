"""GPU-accelerated 3D Yee-grid Maxwell FDTD package (Airy, Fresnel, Mie)."""

from .solver import FDTDConfig, YeeFDTD3D

__all__ = ["FDTDConfig", "YeeFDTD3D"]
