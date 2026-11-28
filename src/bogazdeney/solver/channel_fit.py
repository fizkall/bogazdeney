"""
Kanal eksenini ve genişliğini GERÇEK kıyı çizgisine (OpenStreetMap) oturtma.

Yöntem
------
1. OSM ``natural=coastline`` yolları yerel düzlem koordinatlarına (m) çevrilir.
   OSM kuralı: yol yönünde ilerlerken kara solda, su sağda kalır.
2. Kaba bir başlangıç ekseni (``BOSPHORUS_KNOTS``) eşit aralıklı istasyonlara bölünür.
3. Her istasyonda eksene dik bir doğru çizilir; bu doğrunun kıyı parçalarıyla
   kesişimleri bulunur. Her kesişimde, doğrunun suya mı karaya mı girdiği kıyı
   yolunun yönünden anlaşılır. İstasyonu içeren (ya da en yakın) su aralığı
   [t_sol, t_sağ] iki kıyıyı verir.
4. Kıyıların orta noktası yeni eksen olur; birkaç yinelemede eksen boğazın
   ortasına oturur. Genişlik B = t_sağ − t_sol gerçek kıyıdan ölçülür.

Bu işlem kıyı geometrisi verisinden yapılan deterministik bir hesaptır. Taban
derinliği (batimetri) ölçülmüş veri değildir ve ``BOSPHORUS_KNOTS`` tahminlerinden
eksen boyunca enterpole edilir.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from functools import lru_cache
from typing import List, Optional, Tuple

import numpy as np

from .bosphorus_data import BOSPHORUS_KNOTS, EARTH_RADIUS_M, Knot

COASTLINE_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                              "data", "bosphorus_coastline.json")

#: Eksenin uç noktaları: Karadeniz ağzı ve Marmara ağzı (yaklaşık, kıyıdan bağımsız)
NORTH_MOUTH = (41.2130, 29.1200)   # Rumeli Feneri – Anadolu Feneri hattının hemen içi
SOUTH_MOUTH = (41.0285, 29.0010)   # Kabataş – Üsküdar hattı (Haliç ağzının kuzeyi)


class Projection:
    """Yerel eşdikdörtgen projeksiyon (30 km ölçeğinde hata ihmal edilebilir)."""

    def __init__(self, lat0: float = 41.10, lon0: float = 29.05) -> None:
        self.lat0, self.lon0 = lat0, lon0
        self.k = math.pi / 180.0 * EARTH_RADIUS_M
        self.c = math.cos(math.radians(lat0))

    def to_xy(self, lat, lon):
        return ((np.asarray(lon) - self.lon0) * self.c * self.k,
                (np.asarray(lat) - self.lat0) * self.k)

    def to_latlon(self, x, y):
        return (np.asarray(y) / self.k + self.lat0,
                np.asarray(x) / (self.k * self.c) + self.lon0)


@dataclass
class FittedChannel:
    """Kıyıya oturtulmuş kanal: eksen ve kıyı noktaları (yerel XY, m)."""
    proj: Projection
    s: np.ndarray            # eksen boyunca kümülatif mesafe [m], 0 = Karadeniz
    center: np.ndarray       # (M, 2)
    left: np.ndarray         # (M, 2) batı/sol kıyı (akış yönüne göre)
    right: np.ndarray        # (M, 2)
    width: np.ndarray        # (M,) [m]
    source: dict = field(default_factory=dict)

    @property
    def length(self) -> float:
        return float(self.s[-1])

    def at(self, s_query: np.ndarray):
        """Verilen mesafelerde eksen, kıyılar ve genişlik (doğrusal enterpolasyon)."""
        s_query = np.clip(np.asarray(s_query, float), 0, self.length)
        f = lambda a: np.column_stack([np.interp(s_query, self.s, a[:, 0]),  # noqa: E731
                                       np.interp(s_query, self.s, a[:, 1])])
        return f(self.center), f(self.left), f(self.right), np.interp(s_query, self.s, self.width)

    def project_point(self, lat: float, lon: float) -> float:
        """Bir noktanın eksen üzerindeki en yakın mesafesi [m]."""
        x, y = self.proj.to_xy(lat, lon)
        d = np.hypot(self.center[:, 0] - x, self.center[:, 1] - y)
        return float(self.s[int(np.argmin(d))])


def load_coastline(path: str = COASTLINE_FILE) -> Optional[dict]:
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _segments(ways: List[List[List[float]]], proj: Projection) -> Tuple[np.ndarray, np.ndarray]:
    A, B = [], []
    for w in ways:
        a = np.array(w, float)
        x, y = proj.to_xy(a[:, 0], a[:, 1])
        p = np.column_stack([x, y])
        A.append(p[:-1]); B.append(p[1:])
    return np.vstack(A), np.vstack(B)


def _resample(poly: np.ndarray, n: int) -> Tuple[np.ndarray, np.ndarray]:
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(poly, axis=0).T))]
    s = np.linspace(0, d[-1], n)
    return s, np.column_stack([np.interp(s, d, poly[:, 0]), np.interp(s, d, poly[:, 1])])


def _smooth(a: np.ndarray, w: int) -> np.ndarray:
    if w <= 1:
        return a
    pad = w // 2
    ap = np.pad(a, ((pad, pad), (0, 0)) if a.ndim == 2 else (pad, pad), mode="edge")
    k = np.ones(w) / w
    if a.ndim == 1:
        return np.convolve(ap, k, mode="valid")[: a.size]
    return np.column_stack([np.convolve(ap[:, j], k, mode="valid")[: a.shape[0]]
                            for j in range(a.shape[1])])


def _water_interval(P, n, A, B, reach: float):
    """P noktasından n yönünde dik doğrunun su aralığı (t_sol, t_sağ)."""
    d = B - A
    denom = n[0] * d[:, 1] - n[1] * d[:, 0]          # cross(n, d)
    ok = np.abs(denom) > 1e-9
    AP = A - P
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (AP[:, 0] * d[:, 1] - AP[:, 1] * d[:, 0]) / denom     # doğru parametresi
        u = (AP[:, 0] * n[1] - AP[:, 1] * n[0]) / denom           # parça parametresi
    hit = ok & (u >= 0) & (u <= 1) & (np.abs(t) <= reach)
    if not np.any(hit):
        return None
    th = t[hit]
    # cross(d, n) < 0 → n, kıyının sağına (suya) geçiyor
    enters_water = (d[hit, 0] * n[1] - d[hit, 1] * n[0]) < 0
    order = np.argsort(th)
    th, ew = th[order], enters_water[order]
    # aralık sınırları: (-reach … ilk kesişim) bölgesinin durumu ilk kesişimin tersidir
    bounds = np.r_[-reach, th, reach]
    water = np.r_[not ew[0], ew]                       # her aralığın su olup olmadığı
    intervals = [(bounds[i], bounds[i + 1]) for i in range(len(water)) if water[i]]
    if not intervals:
        return None
    # 0'ı içeren aralık, yoksa en yakını
    best = min(intervals, key=lambda ab: 0 if ab[0] <= 0 <= ab[1] else min(abs(ab[0]), abs(ab[1])))
    return best


def fit_channel(coast: dict, n_stations: int = 260, iterations: int = 4,
                reach: float = 3500.0, knots: Optional[List[Knot]] = None) -> FittedChannel:
    proj = Projection()
    A, B = _segments(coast["ways"], proj)
    knots = knots or BOSPHORUS_KNOTS
    lat = np.array([NORTH_MOUTH[0]] + [k.lat for k in knots[1:-1]] + [SOUTH_MOUTH[0]])
    lon = np.array([NORTH_MOUTH[1]] + [k.lon for k in knots[1:-1]] + [SOUTH_MOUTH[1]])
    x, y = proj.to_xy(lat, lon)
    poly = np.column_stack([x, y])
    s, C = _resample(poly, n_stations)

    for it in range(iterations):
        T = np.gradient(_smooth(C, 9), axis=0)
        T /= np.linalg.norm(T, axis=1, keepdims=True)
        N = np.column_stack([-T[:, 1], T[:, 0]])          # akış yönünün solu
        lo = np.full(len(C), np.nan); hi = np.full(len(C), np.nan)
        for i, (P, nv) in enumerate(zip(C, N)):
            iv = _water_interval(P, nv, A, B, reach)
            if iv is not None and np.isfinite(iv[0]) and np.isfinite(iv[1]):
                lo[i], hi[i] = iv
        good = np.isfinite(lo) & (hi - lo < 3000.0)        # açık denize taşmayan kesitler
        mid = C + N * ((lo + hi) / 2)[:, None]
        mid[~good] = C[~good]
        newC = _smooth(mid, 7)
        newC[:2], newC[-2:] = C[:2], C[-2:]                # uç noktaları sabit
        s, C = _resample(newC, n_stations)

    # son geçiş: kıyılar ve genişlik
    T = np.gradient(_smooth(C, 9), axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    N = np.column_stack([-T[:, 1], T[:, 0]])
    lo = np.full(len(C), np.nan); hi = np.full(len(C), np.nan)
    for i, (P, nv) in enumerate(zip(C, N)):
        iv = _water_interval(P, nv, A, B, reach)
        if iv is not None:
            lo[i], hi[i] = iv
    # açık deniz/uç bölgeler: komşu geçerli değerle sınırla
    valid = np.isfinite(lo) & (hi - lo < 2 * reach - 1)
    idx = np.arange(len(C))
    lo = np.interp(idx, idx[valid], lo[valid]); hi = np.interp(idx, idx[valid], hi[valid])
    lo = _smooth(lo, 3); hi = _smooth(hi, 3)
    left = C + N * lo[:, None]; right = C + N * hi[:, None]
    center = (left + right) / 2
    s2 = np.r_[0, np.cumsum(np.hypot(*np.diff(center, axis=0).T))]
    return FittedChannel(proj, s2, center, left, right, hi - lo,
                         source={k: coast.get(k) for k in ("source", "license", "osm_base",
                                                           "retrieved_at")})


@lru_cache(maxsize=1)
def fitted_channel() -> Optional[FittedChannel]:
    """Paket verisindeki kıyı çizgisinden kanal (yoksa None → eski yaklaşık geometri)."""
    coast = load_coastline()
    return None if coast is None else fit_channel(coast)
