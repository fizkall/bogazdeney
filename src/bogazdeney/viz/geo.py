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
    """Eksen oranı (0..1) → coğrafi konum. Kıyı verisi varsa gerçek kıyıya oturtulmuş
    kanalı, yoksa yaklaşık düğüm poligonunu kullanır."""

    def __init__(self, knots: Optional[List[Knot]] = None, use_coastline: bool = True) -> None:
        from ..solver.channel_fit import fitted_channel
        self.channel = fitted_channel() if use_coastline else None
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
        if self.channel is not None:
            ch = self.channel
            f = np.asarray(fraction, float)
            c = ch.at(np.atleast_1d(f) * ch.length)[0]
            la, lo = ch.proj.to_latlon(c[:, 0], c[:, 1])
            return (float(la[0]), float(lo[0])) if f.ndim == 0 else (la, lo)
        X, Y, _, _ = self.point(fraction)
        return self.to_latlon(X, Y)

    def cell_shapes(self, geo: ChannelGeometry, width_scale: float = 1.0) -> List[CellShape]:
        if self.channel is not None and getattr(geo, "source", "") == "coastline":
            ch = self.channel
            f = (geo.x_faces - geo.x_faces[0]) / geo.length * ch.length
            c, l, r, _ = ch.at(f)
            la, lo = ch.proj.to_latlon(c[:, 0], c[:, 1])
            lal, lol = ch.proj.to_latlon(l[:, 0], l[:, 1])
            lar, lor = ch.proj.to_latlon(r[:, 0], r[:, 1])
            cc = ch.at((geo.x_centers - geo.x_faces[0]) / geo.length * ch.length)[0]
            lac, loc = ch.proj.to_latlon(cc[:, 0], cc[:, 1])
            out = []
            for i in range(geo.n_cells):
                poly = [(lal[i], lol[i]), (lal[i + 1], lol[i + 1]),
                        (lar[i + 1], lor[i + 1]), (lar[i], lor[i])]
                out.append(CellShape(
                    index=i, center=(float(lac[i]), float(loc[i])),
                    polygon=[(float(a), float(b)) for a, b in poly],
                    segment=[(float(la[i]), float(lo[i])), (float(la[i + 1]), float(lo[i + 1]))]))
            return out
        return self._offset_shapes(geo, width_scale)

    def _offset_shapes(self, geo: ChannelGeometry, width_scale: float = 1.0) -> List[CellShape]:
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
