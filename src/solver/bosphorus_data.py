"""
İstanbul Boğazı kanal ekseni için yaklaşık (illüstratif) geometri verisi.

Her düğüm noktası (knot) Boğaz'ın kuzey-güney ekseni üzerinde bir kesiti temsil
eder: eksen koordinatı (enlem/boylam), yaklaşık kanal genişliği B [m] ve
yaklaşık taban kotu z_b [m, ortalama deniz seviyesine göre, negatif = derin].

ÖNEMLİ: Bu değerler yayımlanmış kaba büyüklüklerden (en dar kesit ~700 m
Kandilli–Aşiyan/Rumeli Hisarı civarı, en derin bölge ~110 m Kandilli önü,
güney eşiği ~-35 m) türetilmiş yuvarlatılmış tahminlerdir. Ölçülmüş batimetri
değildir; gerçek çalışmalar için SHODB / EMODnet batimetrisi ile değiştirin.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List

EARTH_RADIUS_M = 6_371_000.0


@dataclass(frozen=True)
class Knot:
    name: str
    lat: float
    lon: float
    width_m: float
    bed_m: float  # taban kotu, negatif


# Kuzeyden (Karadeniz, x=0) güneye (Marmara, x=L) sıralı
BOSPHORUS_KNOTS: List[Knot] = [
    Knot("Karadeniz girişi (Rumeli–Anadolu Feneri)", 41.2240, 29.1170, 3300, -60),
    Knot("Rumeli Kavağı – Anadolu Kavağı",           41.1810, 29.0860, 1400, -70),
    Knot("Sarıyer – Beykoz (Büyükdere koyu)",        41.1520, 29.0720, 2400, -65),
    Knot("Yeniköy – Paşabahçe",                      41.1210, 29.0690, 1300, -55),
    Knot("İstinye – Kanlıca",                        41.1040, 29.0640, 1300, -50),
    Knot("Rumeli Hisarı – Anadolu Hisarı",           41.0870, 29.0600,  760, -70),
    Knot("Kandilli – Aşiyan (en dar kesit)",         41.0790, 29.0540,  700, -110),
    Knot("Arnavutköy (Akıntıburnu) – Vaniköy",       41.0670, 29.0460,  950, -60),
    Knot("Ortaköy – Beylerbeyi",                     41.0460, 29.0330, 1150, -50),
    Knot("Beşiktaş – Üsküdar",                       41.0320, 29.0120, 1700, -42),
    Knot("Sarayburnu – Kadıköy (Marmara çıkışı)",    41.0100, 28.9950, 2300, -35),
]


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """İki nokta arasındaki büyük daire mesafesi [m]."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))


def knot_chainage_m(knots: List[Knot] = BOSPHORUS_KNOTS) -> List[float]:
    """Her düğümün eksen boyunca kümülatif mesafesi (kuzeyden) [m]."""
    s = [0.0]
    for a, b in zip(knots[:-1], knots[1:]):
        s.append(s[-1] + haversine_m(a.lat, a.lon, b.lat, b.lon))
    return s
