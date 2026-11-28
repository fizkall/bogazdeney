"""
Open-Meteo Marine + Weather API istemcisi (API anahtarı gerektirmez).

Uç noktalar:
  * https://marine-api.open-meteo.com/v1/marine
      current = sea_surface_temperature, wave_height, wave_direction, wave_period,
                ocean_current_velocity, ocean_current_direction
  * https://api.open-meteo.com/v1/forecast
      current = temperature_2m, wind_speed_10m, wind_direction_10m
      wind_speed_unit = ms

Sadece standart kütüphane (urllib) kullanır. Test edilebilirlik için HTTP
katmanı ``http_get`` parametresiyle değiştirilebilir.
"""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional

from .stations import STATIONS, Station

MARINE_URL = "https://marine-api.open-meteo.com/v1/marine"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
MARINE_VARS = ["sea_surface_temperature", "wave_height", "wave_direction",
               "wave_period", "ocean_current_velocity", "ocean_current_direction"]
WEATHER_VARS = ["temperature_2m", "wind_speed_10m", "wind_direction_10m"]

HttpGet = Callable[[str, float], dict]


class OpenMeteoError(RuntimeError):
    """Ağ, HTTP veya yanıt-biçimi hatası."""


@dataclass
class StationObservation:
    station_key: str
    time: Optional[str] = None
    sst_c: Optional[float] = None
    wave_height_m: Optional[float] = None
    wave_direction_deg: Optional[float] = None
    wave_period_s: Optional[float] = None
    current_velocity_ms: Optional[float] = None
    current_direction_deg: Optional[float] = None
    wind_speed_ms: Optional[float] = None
    wind_direction_deg: Optional[float] = None  # meteorolojik: rüzgârın GELDİĞİ yön
    air_temp_c: Optional[float] = None
    filled_from_fallback: List[str] = field(default_factory=list)

    FIELDS = ("sst_c", "wave_height_m", "wave_direction_deg", "wave_period_s",
              "current_velocity_ms", "current_direction_deg", "wind_speed_ms",
              "wind_direction_deg", "air_temp_c")

    def missing(self) -> List[str]:
        return [f for f in self.FIELDS if getattr(self, f) is None]

    def to_dict(self) -> dict:
        return asdict(self)


def _default_http_get(url: str, timeout: float) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "bogaz-akinti/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception as exc:  # ağ, DNS, zaman aşımı, JSON
        raise OpenMeteoError(f"{url.split('?')[0]}: {exc}") from exc


def _speed_to_ms(value: Optional[float], unit: str) -> Optional[float]:
    if value is None:
        return None
    unit = (unit or "").lower().replace(" ", "")
    factor = {"km/h": 1 / 3.6, "kmh": 1 / 3.6, "m/s": 1.0, "ms": 1.0,
              "mph": 0.44704, "kn": 0.514444, "knots": 0.514444}.get(unit, 1 / 3.6)
    return float(value) * factor


class OpenMeteoClient:
    def __init__(self, timeout: float = 8.0, http_get: Optional[HttpGet] = None) -> None:
        self.timeout = timeout
        self._get = http_get or _default_http_get

    @staticmethod
    def build_url(base: str, lat: float, lon: float, variables: List[str],
                  extra: Optional[Dict[str, str]] = None) -> str:
        params = {"latitude": f"{lat:.4f}", "longitude": f"{lon:.4f}",
                  "current": ",".join(variables), "timezone": "Europe/Istanbul"}
        params.update(extra or {})
        return f"{base}?{urllib.parse.urlencode(params)}"

    def _current(self, data: dict) -> tuple:
        if "error" in data and data.get("error"):
            raise OpenMeteoError(data.get("reason", "Open-Meteo hata döndürdü"))
        cur = data.get("current")
        if not isinstance(cur, dict):
            raise OpenMeteoError("Yanıtta 'current' bloğu yok.")
        return cur, data.get("current_units", {}) or {}

    def fetch_marine(self, lat: float, lon: float) -> dict:
        url = self.build_url(MARINE_URL, lat, lon, MARINE_VARS)
        cur, units = self._current(self._get(url, self.timeout))
        return {
            "time": cur.get("time"),
            "sst_c": cur.get("sea_surface_temperature"),
            "wave_height_m": cur.get("wave_height"),
            "wave_direction_deg": cur.get("wave_direction"),
            "wave_period_s": cur.get("wave_period"),
            "current_velocity_ms": _speed_to_ms(cur.get("ocean_current_velocity"),
                                                units.get("ocean_current_velocity", "km/h")),
            "current_direction_deg": cur.get("ocean_current_direction"),
        }

    def fetch_weather(self, lat: float, lon: float) -> dict:
        url = self.build_url(WEATHER_URL, lat, lon, WEATHER_VARS, {"wind_speed_unit": "ms"})
        cur, units = self._current(self._get(url, self.timeout))
        return {
            "time": cur.get("time"),
            "air_temp_c": cur.get("temperature_2m"),
            "wind_speed_ms": _speed_to_ms(cur.get("wind_speed_10m"),
                                          units.get("wind_speed_10m", "m/s")),
            "wind_direction_deg": cur.get("wind_direction_10m"),
        }

    def fetch_station(self, station: Station) -> StationObservation:
        m = self.fetch_marine(station.lat, station.lon)
        w = self.fetch_weather(station.lat, station.lon)
        time = m.pop("time", None) or w.get("time")
        w.pop("time", None)
        return StationObservation(station_key=station.key, time=time, **m, **w)

    def fetch_all(self, stations: Optional[List[Station]] = None) -> Dict[str, StationObservation]:
        return {s.key: self.fetch_station(s) for s in (stations or STATIONS)}
