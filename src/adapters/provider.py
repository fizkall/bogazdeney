"""
Veri sağlayıcı: canlı Open-Meteo verisi + otomatik çevrimdışı fallback.

Modlar
------
* ``"auto"``    – önce canlı veri; ağ/API hatasında senaryoya düşer.
* ``"live"``    – yalnızca canlı veri; hata yükseltir.
* ``"offline"`` – doğrudan yerel JSON senaryosu.

Canlı veride tek tek eksik alanlar (ör. Marine ızgarası karaya denk geldiği
için SST = null) yedek senaryodaki aynı istasyon değeriyle doldurulur ve
``notes`` listesine yazılır.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np

from .open_meteo import OpenMeteoClient, OpenMeteoError, StationObservation
from .scenarios import load_scenario
from .stations import STATIONS, STATION_BY_KEY
from .wind_forcing import BoundaryForcing, mean_wind, wind_to_boundary


@dataclass
class Conditions:
    source: str                         # "live" | "offline" | "offline-fallback"
    scenario: Optional[str]
    stations: Dict[str, StationObservation]
    forcing: BoundaryForcing
    retrieved_at: str
    notes: List[str] = field(default_factory=list)

    def temperature_profile(self, axis_fraction: np.ndarray) -> np.ndarray:
        """İstasyon SST'lerini kanal ekseni boyunca doğrusal enterpole et."""
        pts = sorted((STATION_BY_KEY[k].axis_fraction, o.sst_c)
                     for k, o in self.stations.items()
                     if k in STATION_BY_KEY and o.sst_c is not None)
        if not pts:
            raise ValueError("SST verisi yok.")
        xs, ts = zip(*pts)
        return np.interp(np.asarray(axis_fraction, float), xs, ts)

    @property
    def provenance(self) -> str:
        return PROVENANCE.get(self.source, self.source)

    @property
    def is_real(self) -> bool:
        return self.source in {"live", "cache"}

    def to_dict(self) -> dict:
        return {"source": self.source, "provenance": self.provenance,
                "is_real_data": self.is_real, "scenario": self.scenario,
                "retrieved_at": self.retrieved_at, "notes": self.notes,
                "forcing": self.forcing.to_dict(),
                "stations": {k: v.to_dict() for k, v in self.stations.items()}}


def _scenario_observations(sc: dict) -> Dict[str, StationObservation]:
    out = {}
    for key, vals in sc["stations"].items():
        allowed = {k: v for k, v in vals.items() if k in StationObservation.FIELDS}
        out[key] = StationObservation(station_key=key, time=None, **allowed)
    return out


def _forcing(obs: Dict[str, StationObservation], base_delta_eta: float,
             **kw) -> BoundaryForcing:
    ws, wd = mean_wind([o.wind_speed_ms for o in obs.values()],
                       [o.wind_direction_deg for o in obs.values()])
    return wind_to_boundary(ws, wd, base_delta_eta=base_delta_eta, **kw)


CACHE_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "..", "..", "data", "cache"))
CACHE_FILE = os.path.join(CACHE_DIR, "open_meteo_latest.json")

#: Veri kökeni etiketleri (deney kayıtlarına aynen yazılır)
PROVENANCE = {
    "live": "Open-Meteo canlı yanıt (bu koşuda çekildi)",
    "cache": "Open-Meteo kayıtlı gerçek yanıt (önceki bir koşuda çekilip önbelleğe yazıldı)",
    "offline": "SENTETİK senaryo (ölçüm değil; yalnızca test/gösterim)",
    "offline-fallback": "SENTETİK senaryo (canlı/önbellek veri yok; otomatik düşüş)",
}


class NoRealDataError(RuntimeError):
    """Canlı veya kayıtlı gerçek veri yok ve sentetik veriye izin verilmedi."""


def save_cache(obs: Dict[str, StationObservation], retrieved_at: str,
               path: str = CACHE_FILE) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"retrieved_at": retrieved_at, "api": "open-meteo",
                   "stations": {k: v.to_dict() for k, v in obs.items()}},
                  fh, ensure_ascii=False, indent=2)
    return path


def load_cache(path: str = CACHE_FILE) -> tuple:
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    obs = {}
    for k, v in d["stations"].items():
        v = dict(v)
        v.pop("station_key", None)
        obs[k] = StationObservation(station_key=k, **v)
    return obs, d["retrieved_at"]


def _fill_from_neighbours(obs: Dict[str, StationObservation], notes: List[str]) -> List[str]:
    """Eksik alanları başka istasyonun GERÇEK değeriyle doldur (eksen üzerinde en yakın)."""
    still_missing = []
    for key, o in obs.items():
        for f in o.missing():
            pos = STATION_BY_KEY[key].axis_fraction if key in STATION_BY_KEY else 0.5
            cands = sorted(((abs(STATION_BY_KEY[k].axis_fraction - pos), k, getattr(q, f))
                            for k, q in obs.items()
                            if k != key and k in STATION_BY_KEY and getattr(q, f) is not None))
            if cands:
                setattr(o, f, cands[0][2])
                o.filled_from_fallback.append(f"{f}<-{cands[0][1]}")
                notes.append(f"{key}.{f}: yanıtta yok → komşu istasyon '{cands[0][1]}' gerçek değeri")
            else:
                still_missing.append(f"{key}.{f}")
    return still_missing


def get_conditions(mode: str = "auto", scenario: str = "sakin_sonbahar",
                   client: Optional[OpenMeteoClient] = None,
                   base_delta_eta: Optional[float] = None,
                   allow_synthetic: bool = True, use_cache: bool = True,
                   cache_path: str = CACHE_FILE, **forcing_kw) -> Conditions:
    """Koşulları getir.

    mode:
      * "auto"    – canlı → kayıtlı önbellek → (allow_synthetic ise) sentetik senaryo
      * "live"    – yalnızca canlı; hata yükseltir
      * "cache"   – yalnızca kayıtlı önbellek
      * "offline" – açıkça sentetik senaryo
    """
    if mode not in {"auto", "live", "cache", "offline"}:
        raise ValueError("mode: 'auto' | 'live' | 'cache' | 'offline'")
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    notes: List[str] = []
    real_eta = 0.35 if base_delta_eta is None else base_delta_eta

    if mode in {"auto", "live"}:
        client = client or OpenMeteoClient()
        try:
            obs = client.fetch_all(STATIONS)
            missing = _fill_from_neighbours(obs, notes)
            if any(m.endswith(".sst_c") for m in missing) and len(missing) >= len(obs):
                raise OpenMeteoError(f"Kullanılabilir SST yok: {missing}")
            if use_cache:
                save_cache(obs, now, cache_path)
            return Conditions("live", None, obs, _forcing(obs, real_eta, **forcing_kw),
                              now, notes)
        except (OpenMeteoError, OSError, ValueError, KeyError, TypeError) as exc:
            if mode == "live":
                raise
            notes.append(f"Canlı veri alınamadı: {exc}")

    if mode in {"auto", "cache"} and use_cache:
        try:
            obs, when = load_cache(cache_path)
            notes.append(f"Kayıtlı gerçek Open-Meteo yanıtı kullanıldı (çekilme: {when}).")
            return Conditions("cache", None, obs, _forcing(obs, real_eta, **forcing_kw),
                              when, notes)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            if mode == "cache":
                raise NoRealDataError(f"Önbellek okunamadı: {exc}") from exc
            notes.append("Kayıtlı önbellek yok.")

    if mode == "auto" and not allow_synthetic:
        raise NoRealDataError("Canlı veri ve kayıtlı önbellek yok; sentetik veriye izin "
                              "verilmedi (--allow-synthetic ile açıkça izin verin).")
    sc = load_scenario(scenario)
    d_eta = sc["base_delta_eta_m"] if base_delta_eta is None else base_delta_eta
    source = "offline" if mode == "offline" else "offline-fallback"
    notes.append(f"SENTETİK senaryo kullanıldı: '{scenario}' (ölçüm değildir).")
    obs = _scenario_observations(sc)
    return Conditions(source, scenario, obs, _forcing(obs, d_eta, **forcing_kw), now, notes)
