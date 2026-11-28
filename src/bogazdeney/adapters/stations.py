"""Boğaz boyunca veri çekilen örnekleme istasyonları."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class Station:
    key: str
    name: str
    lat: float
    lon: float
    axis_fraction: float  # kanal ekseninde konum: 0 = Karadeniz, 1 = Marmara


# Not: Open-Meteo Marine ızgarası dar boğazda karaya denk gelebilir; bu yüzden
# uç istasyonlar hafifçe açık denize kaydırılmıştır.
STATIONS: List[Station] = [
    Station("karadeniz", "Karadeniz girişi", 41.245, 29.130, 0.0),
    Station("orta", "Orta kesim (Kandilli–Bebek)", 41.078, 29.053, 0.5),
    Station("marmara", "Marmara çıkışı", 40.995, 28.990, 1.0),
]

STATION_BY_KEY = {s.key: s for s in STATIONS}
