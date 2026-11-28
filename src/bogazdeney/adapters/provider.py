"""
Gerçek hava/deniz koşulları sağlayıcısı — sentetik veri ÜRETMEZ.

Sıra:
  1. ``live``  – Open-Meteo'dan canlı yanıt (başarılıysa önbelleğe yazılır)
  2. ``cache`` – daha önce çekilmiş GERÇEK bir yanıtın önbelleği (çekilme zamanıyla)
  3. ``unavailable`` – hiçbiri yoksa: sayı uydurulmaz, durum ve nedeni kaydedilir.

Alan düzeyinde de aynı kural geçerlidir: yanıtta olmayan bir alan ``None``
kalır ve ``missing_fields`` listesinde raporlanır; başka bir değerle doldurulmaz.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np

from .open_meteo import OpenMeteoClient, OpenMeteoError, StationObservation
from .stations import STATIONS, STATION_BY_KEY
from .wind_forcing import BoundaryForcing, mean_wind, wind_to_boundary

DEFAULT_CACHE_DIR = os.environ.get("BOGAZDENEY_CACHE_DIR",
                                   os.path.join(os.getcwd(), ".bogazdeney_cache"))

PROVENANCE = {
    "live": "Open-Meteo canlı yanıt (bu koşuda çekildi)",
    "cache": "Open-Meteo kayıtlı gerçek yanıt (önceki bir koşuda çekildi)",
    "unavailable": "Gerçek veri alınamadı; değer üretilmedi",
}


@dataclass
class Conditions:
    status: str                                   # "live" | "cache" | "unavailable"
    stations: Dict[str, StationObservation]
    retrieved_at: Optional[str]
    notes: List[str] = field(default_factory=list)
    forcing: Optional[BoundaryForcing] = None
    base_delta_eta: float = 0.35

    @property
    def available(self) -> bool:
        return self.status in {"live", "cache"}

    @property
    def provenance(self) -> str:
        return PROVENANCE[self.status]

    def missing_fields(self) -> List[str]:
        return [f"{k}.{f}" for k, o in self.stations.items() for f in o.missing()]

    def has_temperature(self) -> bool:
        return any(o.sst_c is not None for o in self.stations.values())

    def temperature_profile(self, axis_fraction: np.ndarray) -> Optional[np.ndarray]:
        """Ölçülmüş SST'lerin eksen boyunca doğrusal enterpolasyonu (yoksa None).

        Bu bir modelleme adımıdır (istasyonlar arası doğrusal enterpolasyon),
        yeni ölçüm değildir; kayıtta ``temperature_method`` olarak belirtilir.
        """
        pts = sorted((STATION_BY_KEY[k].axis_fraction, o.sst_c)
                     for k, o in self.stations.items()
                     if k in STATION_BY_KEY and o.sst_c is not None)
        if not pts:
            return None
        xs, ts = zip(*pts)
        return np.interp(np.asarray(axis_fraction, float), xs, ts)

    def to_dict(self) -> dict:
        return {"status": self.status, "provenance": self.provenance,
                "retrieved_at": self.retrieved_at, "notes": self.notes,
                "missing_fields": self.missing_fields(),
                "base_delta_eta_m": self.base_delta_eta,
                "forcing": self.forcing.to_dict() if self.forcing else None,
                "stations": {k: v.to_dict() for k, v in self.stations.items()}}


def cache_file(cache_dir: Optional[str] = None) -> str:
    return os.path.join(cache_dir or DEFAULT_CACHE_DIR, "open_meteo_latest.json")


def save_cache(obs: Dict[str, StationObservation], retrieved_at: str, path: str) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"retrieved_at": retrieved_at, "api": "open-meteo",
                   "stations": {k: v.to_dict() for k, v in obs.items()}},
                  fh, ensure_ascii=False, indent=2)
    return path


def load_cache(path: str):
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    obs = {}
    for k, v in d["stations"].items():
        v = {f: v.get(f) for f in StationObservation.FIELDS + ("time",)}
        obs[k] = StationObservation(station_key=k, **v)
    return obs, d["retrieved_at"]


def _forcing(obs: Dict[str, StationObservation], base_delta_eta: float,
             notes: List[str], **kw) -> Optional[BoundaryForcing]:
    winds = [(o.wind_speed_ms, o.wind_direction_deg) for o in obs.values()]
    usable = [(s, d) for s, d in winds if s is not None and d is not None]
    if not usable:
        notes.append("Hiçbir istasyonda rüzgâr hızı/yönü yok → sınır koşulu hesaplanamadı.")
        return None
    ws, wd = mean_wind([s for s, _ in usable], [d for _, d in usable])
    return wind_to_boundary(ws, wd, base_delta_eta=base_delta_eta, **kw)


def get_conditions(mode: str = "auto", client: Optional[OpenMeteoClient] = None,
                   cache_dir: Optional[str] = None, base_delta_eta: float = 0.35,
                   write_cache: bool = True, **forcing_kw) -> Conditions:
    """Gerçek koşulları getir; hiçbir koşulda sentetik değer üretmez.

    mode: "auto" (canlı → önbellek), "live" (yalnızca canlı), "cache" (yalnızca önbellek)
    """
    if mode not in {"auto", "live", "cache"}:
        raise ValueError("mode: 'auto' | 'live' | 'cache'")
    path = cache_file(cache_dir)
    notes: List[str] = []

    if mode in {"auto", "live"}:
        client = client or OpenMeteoClient()
        try:
            obs = client.fetch_all(STATIONS)
            now = datetime.now(timezone.utc).isoformat(timespec="seconds")
            if write_cache:
                save_cache(obs, now, path)
            c = Conditions("live", obs, now, notes, base_delta_eta=base_delta_eta)
            c.forcing = _forcing(obs, base_delta_eta, notes, **forcing_kw)
            return c
        except (OpenMeteoError, OSError, ValueError, KeyError, TypeError) as exc:
            notes.append(f"Canlı veri alınamadı: {exc}")

    if mode in {"auto", "cache"}:
        try:
            obs, when = load_cache(path)
            notes.append(f"Kayıtlı gerçek Open-Meteo yanıtı kullanıldı (çekilme: {when}).")
            c = Conditions("cache", obs, when, notes, base_delta_eta=base_delta_eta)
            c.forcing = _forcing(obs, base_delta_eta, notes, **forcing_kw)
            return c
        except FileNotFoundError:
            notes.append(f"Önbellek yok: {path}")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            notes.append(f"Önbellek okunamadı: {exc}")

    return Conditions("unavailable", {}, None, notes, base_delta_eta=base_delta_eta)
