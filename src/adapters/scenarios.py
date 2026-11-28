"""Çevrimdışı senaryo profili okuyucusu (data/scenarios/*.json)."""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

DEFAULT_SCENARIO_DIR = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "scenarios"))

REQUIRED_STATION_KEYS = {"sst_c", "wind_speed_ms", "wind_direction_deg"}


class ScenarioError(ValueError):
    pass


def scenario_dir() -> str:
    return os.environ.get("BOGAZ_SCENARIO_DIR", DEFAULT_SCENARIO_DIR)


def list_scenarios(directory: Optional[str] = None) -> List[str]:
    d = directory or scenario_dir()
    if not os.path.isdir(d):
        return []
    return sorted(f[:-5] for f in os.listdir(d) if f.endswith(".json"))


def validate_scenario(data: dict) -> dict:
    for key in ("name", "stations", "base_delta_eta_m"):
        if key not in data:
            raise ScenarioError(f"Senaryoda '{key}' alanı eksik.")
    stations: Dict[str, dict] = data["stations"]
    if not stations:
        raise ScenarioError("Senaryoda en az bir istasyon olmalı.")
    for sk, sv in stations.items():
        missing = REQUIRED_STATION_KEYS - set(sv)
        if missing:
            raise ScenarioError(f"{sk} istasyonunda eksik alanlar: {sorted(missing)}")
    return data


def load_scenario(name_or_path: str, directory: Optional[str] = None) -> dict:
    """İsimle (``kuvvetli_poyraz``) ya da dosya yoluyla senaryo yükle."""
    if os.path.isfile(name_or_path):
        path = name_or_path
    else:
        path = os.path.join(directory or scenario_dir(), f"{name_or_path}.json")
        if not os.path.isfile(path):
            raise ScenarioError(f"Senaryo bulunamadı: {name_or_path!r}. "
                                f"Mevcut: {list_scenarios(directory)}")
    with open(path, encoding="utf-8") as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError as exc:
            raise ScenarioError(f"{path}: geçersiz JSON ({exc})") from exc
    return validate_scenario(data)
