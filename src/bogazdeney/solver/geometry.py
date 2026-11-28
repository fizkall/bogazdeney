"""
1D kanal geometrisi: hücre merkezleri, hücre yüzleri, değişken genişlik B(x)
ve taban topoğrafyası z_b(x).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

from .bosphorus_data import BOSPHORUS_KNOTS, Knot, knot_chainage_m

#: Boğaz'ın kabul gören yaklaşık uzunluğu [m]. Sadeleştirilmiş eksen poligonu
#: kıvrımları kestiği için daha kısa çıkar; kesit konumları bu uzunluğa ölçeklenir.
BOSPHORUS_LENGTH_M = 31_000.0


@dataclass
class ChannelGeometry:
    """Sonlu hacim ağı + kesit özellikleri.

    Attributes
    ----------
    x_faces : (N+1,) hücre yüzü konumları [m]
    x_centers : (N,) hücre merkezleri [m]
    width_faces : (N+1,) yüzlerdeki kanal genişliği B [m]
    width_cells : (N,) hücre merkezlerindeki genişlik [m]
    bed_cells : (N,) hücre taban kotu z_b [m]
    """

    x_faces: np.ndarray
    width_faces: np.ndarray
    bed_cells: np.ndarray
    width_cells: np.ndarray = field(init=False)
    x_centers: np.ndarray = field(init=False)
    labels: List[tuple] = field(default_factory=list)  # (x, isim)

    def __post_init__(self) -> None:
        self.x_faces = np.asarray(self.x_faces, dtype=float)
        self.width_faces = np.asarray(self.width_faces, dtype=float)
        self.bed_cells = np.asarray(self.bed_cells, dtype=float)
        self.x_centers = 0.5 * (self.x_faces[:-1] + self.x_faces[1:])
        self.width_cells = 0.5 * (self.width_faces[:-1] + self.width_faces[1:])
        n = self.x_centers.size
        if self.width_faces.size != n + 1 or self.bed_cells.size != n:
            raise ValueError("Geometri dizilerinin boyutları uyumsuz.")
        if np.any(self.width_faces <= 0):
            raise ValueError("Kanal genişliği pozitif olmalı.")
        if np.any(np.diff(self.x_faces) <= 0):
            raise ValueError("x_faces kesin artan olmalı.")

    @property
    def n_cells(self) -> int:
        return self.x_centers.size

    @property
    def dx(self) -> np.ndarray:
        return np.diff(self.x_faces)

    @property
    def length(self) -> float:
        return float(self.x_faces[-1] - self.x_faces[0])


def from_functions(length: float, n_cells: int,
                   width_fn: Callable[[np.ndarray], np.ndarray],
                   bed_fn: Callable[[np.ndarray], np.ndarray]) -> ChannelGeometry:
    """Uniform ağ üzerinde analitik B(x) ve z_b(x) fonksiyonlarından geometri."""
    xf = np.linspace(0.0, length, n_cells + 1)
    xc = 0.5 * (xf[:-1] + xf[1:])
    return ChannelGeometry(xf, np.broadcast_to(width_fn(xf), xf.shape).copy(),
                           np.broadcast_to(bed_fn(xc), xc.shape).copy())


def uniform_channel(length: float, n_cells: int, width: float = 1.0,
                    bed: float = 0.0) -> ChannelGeometry:
    """Sabit genişlik ve düz tabanlı kanal (test/doğrulama için)."""
    return from_functions(length, n_cells, lambda x: np.full_like(x, width),
                          lambda x: np.full_like(x, bed))


def bosphorus_geometry(n_cells: int = 200,
                       knots: Optional[List[Knot]] = None,
                       length: float = BOSPHORUS_LENGTH_M,
                       smooth_cells: int = 3) -> ChannelGeometry:
    """İstanbul Boğazı için yaklaşık geometri.

    Düğüm noktaları arasında doğrusal enterpolasyon yapılır, ardından
    sayısal olarak sert sıçramaları yumuşatmak için kısa bir hareketli
    ortalama uygulanır. x=0 Karadeniz girişi, x=L Marmara çıkışıdır.
    """
    knots = knots or BOSPHORUS_KNOTS
    s = np.asarray(knot_chainage_m(knots))
    s = s / s[-1] * length  # eksen kıvrımlarını telafi eden ölçekleme
    width = np.array([k.width_m for k in knots])
    bed = np.array([k.bed_m for k in knots])

    xf = np.linspace(0.0, length, n_cells + 1)
    xc = 0.5 * (xf[:-1] + xf[1:])
    bf = np.interp(xf, s, width)
    zc = np.interp(xc, s, bed)
    if smooth_cells > 1:
        bf = _smooth(bf, smooth_cells)
        zc = _smooth(zc, smooth_cells)
    labels = [(float(si), k.name) for si, k in zip(s, knots)]
    return ChannelGeometry(xf, bf, zc, labels=labels)


def _smooth(a: np.ndarray, w: int) -> np.ndarray:
    pad = w // 2
    ap = np.pad(a, pad, mode="edge")
    return np.convolve(ap, np.ones(w) / w, mode="valid")[: a.size]
