"""
1D eksen hücrelerini coğrafi koordinatlara eşleme.

Kanal ekseni, ``solver.bosphorus_data.BOSPHORUS_KNOTS`` poligon çizgisidir.
Bir hücrenin eksen konumu x, eksen uzunluğuna oranlanarak poligon üzerinde
enterpole edilir; hücre poligonu, eksene dik yönde ±B(x)/2 ötelenerek kurulur
(yerel eşdikdörtgen projeksiyon — 30 km ölçeğinde hata ihmal edilebilir).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from ..solver.bosphorus_data import BOSPHORUS_KNOTS, EARTH_RADIUS_M, Knot, knot_chainage_m
from ..solver.geometry import ChannelGeometry

LatLon = Tuple[float, float]


@dataclass
class CellShape:
    index: int
    center: LatLon
    polygon: List[LatLon]   # 4 köşe (Leaflet sırası: lat, lon)
    segment: List[LatLon]   # eksen üzerindeki giriş-çıkış noktaları


class AxisMapper:
    def __init__(self, knots: Optional[List[Knot]] = None) -> None:
        knots = knots or BOSPHORUS_KNOTS
        self.lat = np.array([k.lat for k in knots])
        self.lon = np.array([k.lon for k in knots])
        self.lat0 = float(self.lat.mean()); self.lon0 = float(self.lon.mean())
        self._k = np.pi / 180.0 * EARTH_RADIUS_M
        self._coslat = np.cos(np.radians(self.lat0))
        X, Y = self.to_xy(self.lat, self.lon)
        s = np.asarray(knot_chainage_m(knots))
        self.frac = s / s[-1]
        self.X, self.Y = X, Y

    # yerel projeksiyon
    def to_xy(self, lat, lon):
        return ((np.asarray(lon) - self.lon0) * self._coslat * self._k,
                (np.asarray(lat) - self.lat0) * self._k)

    def to_latlon(self, X, Y):
        return (np.asarray(Y) / self._k + self.lat0,
                np.asarray(X) / (self._k * self._coslat) + self.lon0)

    def point(self, fraction) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Eksen oranı (0..1) için (X, Y, tx, ty): konum ve birim teğet."""
        f = np.clip(np.asarray(fraction, float), 0.0, 1.0)
        X = np.interp(f, self.frac, self.X); Y = np.interp(f, self.frac, self.Y)
        eps = 2e-3
        X1 = np.interp(np.clip(f + eps, 0, 1), self.frac, self.X)
        Y1 = np.interp(np.clip(f + eps, 0, 1), self.frac, self.Y)
        X0 = np.interp(np.clip(f - eps, 0, 1), self.frac, self.X)
        Y0 = np.interp(np.clip(f - eps, 0, 1), self.frac, self.Y)
        tx, ty = X1 - X0, Y1 - Y0
        n = np.hypot(tx, ty); n = np.where(n == 0, 1, n)
        return X, Y, tx / n, ty / n

    def latlon_at(self, fraction):
        X, Y, _, _ = self.point(fraction)
        return self.to_latlon(X, Y)

    def cell_shapes(self, geo: ChannelGeometry, width_scale: float = 1.0) -> List[CellShape]:
        f_faces = (geo.x_faces - geo.x_faces[0]) / geo.length
        X, Y, tx, ty = self.point(f_faces)
        nx, ny = -ty, tx  # sola dik
        half = 0.5 * geo.width_faces * width_scale
        lat_c, lon_c = self.latlon_at((geo.x_centers - geo.x_faces[0]) / geo.length)
        la, lo = self.to_latlon(X, Y)
        lal, lol = self.to_latlon(X + nx * half, Y + ny * half)
        lar, lor = self.to_latlon(X - nx * half, Y - ny * half)
        shapes = []
        for i in range(geo.n_cells):
            poly = [(lal[i], lol[i]), (lal[i + 1], lol[i + 1]),
                    (lar[i + 1], lor[i + 1]), (lar[i], lor[i])]
            shapes.append(CellShape(
                index=i, center=(float(lat_c[i]), float(lon_c[i])),
                polygon=[(float(a), float(b)) for a, b in poly],
                segment=[(float(la[i]), float(lo[i])), (float(la[i + 1]), float(lo[i + 1]))]))
        return shapes
