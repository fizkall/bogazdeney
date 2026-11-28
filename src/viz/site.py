"""
Statik site üretici: ``site/index.html`` (tek dosya, veri gömülü).

Site üç sekmeden oluşur:
  * Harita          – senaryo/tür/görünüm seçici, tek lejant, hücreye dokununca bilgi kartı
  * Deney & Zeta    – deney kayıtları (run_id), değişmez kontrolleri, zeta aralık
                      istatistikleri, örnekleyici karşılaştırması, hassasiyet taraması
  * Hakkında        – Riemann problemi ≠ Riemann hipotezi, veri kökeni, sınırlamalar

Kullanım:
    python src/viz/site.py              # site/index.html üret
"""
from __future__ import annotations

import glob
import json
import os
import sys
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, ".."))
ROOT = os.path.normpath(os.path.join(SRC, ".."))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from adapters import get_conditions, list_scenarios, load_scenario  # noqa: E402
from adapters.provider import CACHE_FILE  # noqa: E402
from adapters.stations import STATIONS  # noqa: E402
from ecology import SPECIES, compute_all_species  # noqa: E402
from solver import bosphorus_geometry, run_bosphorus  # noqa: E402
from viz.geo import AxisMapper  # noqa: E402

TEMPLATE = os.path.join(HERE, "site_template.html")
SITE_DIR = os.path.join(ROOT, "site")
REPO_URL = "https://github.com/fizkall/bogazdeney"


def _r(a, nd=3):
    return np.round(np.asarray(a, float), nd).tolist()


def _local_maxima(a: np.ndarray, threshold: float, min_sep: int, k: int = 8) -> List[int]:
    idx: List[int] = []
    for i in np.argsort(-a):
        if a[i] < threshold:
            break
        if all(abs(i - j) >= min_sep for j in idx):
            idx.append(int(i))
        if len(idx) >= k:
            break
    return sorted(idx)


def scenario_payload(cond, label: str, n_cells: int, hours: float) -> dict:
    fc = cond.forcing
    geo = bosphorus_geometry(n_cells)
    sim = run_bosphorus(eta_north=fc.eta_north, eta_south=fc.eta_south, n_cells=n_cells,
                        t_end=hours * 3600, n_snapshots=4, wind_stress=fc.wind_stress_pa,
                        geometry=geo)
    f = sim.final()
    frac = (geo.x_centers - geo.x_faces[0]) / geo.length
    temp = cond.temperature_profile(frac)
    hab = compute_all_species(f["x"], f["u"], f["h"], geo.width_cells, temp)
    species = {}
    for k, r in hab.items():
        sh = r.array("shelter")
        species[k] = {"cost": _r(r.array("energy_cost"), 1), "hsi": _r(r.array("hsi"), 1),
                      "shelter": _r(sh, 1),
                      "passable": [c.passable for c in r.cells],
                      "refuges": _local_maxima(sh, 20.0, max(3, n_cells // 15)),
                      "summary": r.summary()}
    desc = ""
    if cond.scenario:
        try:
            sc = load_scenario(cond.scenario)
            desc = sc.get("description", "")
            label = sc.get("title", label)
        except Exception:  # noqa: BLE001
            pass
    return {"label": label, "description": desc, "source": cond.source,
            "is_real": cond.is_real, "provenance": cond.provenance,
            "retrieved_at": cond.retrieved_at, "notes": cond.notes,
            "forcing": cond.forcing.to_dict(),
            "stations": {k: v.to_dict() for k, v in cond.stations.items()},
            "u": _r(f["u"], 3), "h": _r(f["h"], 1), "temp": _r(temp, 2),
            "species": species}


def geometry_payload(n_cells: int) -> dict:
    geo = bosphorus_geometry(n_cells)
    m = AxisMapper()
    shapes = m.cell_shapes(geo)
    labels = []
    for x0, name in geo.labels:
        lat, lon = m.latlon_at(x0 / geo.length)
        labels.append({"name": name, "lat": round(float(lat), 5), "lon": round(float(lon), 5),
                       "km": round(x0 / 1000, 2)})
    return {"n": geo.n_cells, "x_km": _r(geo.x_centers / 1000, 3),
            "width": _r(geo.width_cells, 0), "bed": _r(geo.bed_cells, 1),
            "poly": [[[round(a, 5), round(b, 5)] for a, b in s.polygon] for s in shapes],
            "center": [[round(s.center[0], 5), round(s.center[1], 5)] for s in shapes],
            "seg": [[[round(a, 5), round(b, 5)] for a, b in s.segment] for s in shapes],
            "labels": labels,
            "stations": [{"key": s.key, "name": s.name, "lat": s.lat, "lon": s.lon}
                         for s in STATIONS]}


def experiment_payloads(limit: int = 6) -> List[dict]:
    out = []
    for p in sorted(glob.glob(os.path.join(ROOT, "experiments", "run_*.json")))[-limit:][::-1]:
        with open(p, encoding="utf-8") as fh:
            d = json.load(fh)
        sens = d["layers"]["bosphorus_fluid_habitat"].get("sensitivity", {})
        for v in sens.get("by_sampler", {}).values():
            v.pop("unit_cube", None)
        d["layers"]["bosphorus_fluid_habitat"].pop("profile", None)
        out.append(d)
    return out


def build_site(n_cells: int = 150, hours: float = 12.0, out_dir: str = SITE_DIR,
               log=print) -> str:
    scenarios: Dict[str, dict] = {}
    if os.path.isfile(CACHE_FILE):
        try:
            c = get_conditions("cache")
            scenarios["gercek_kayit"] = scenario_payload(c, "Gerçek kayıt (Open-Meteo)",
                                                         n_cells, hours)
        except Exception as exc:  # noqa: BLE001
            log(f"önbellek atlandı: {exc}")
    order = sorted(list_scenarios(), key=lambda k: (k != "sakin_sonbahar", k))
    for sc in order:
        log(f"senaryo: {sc}")
        scenarios[sc] = scenario_payload(get_conditions("offline", sc), sc, n_cells, hours)

    data = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "repo": REPO_URL,
        "geometry": geometry_payload(n_cells),
        "species": {k: {"name": s.name_tr, "latin": s.latin, "group": s.group,
                        "sustained": s.sustained_speed, "burst": s.burst_speed,
                        "t_opt": [s.temp_opt_min, s.temp_opt_max]}
                    for k, s in SPECIES.items()},
        "scenarios": scenarios,
        "experiments": experiment_payloads(),
    }
    with open(TEMPLATE, encoding="utf-8") as fh:
        tpl = fh.read()
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = tpl.replace("/*__DATA__*/null", blob)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "index.html")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(html)
    log(f"site: {path} ({len(html) // 1024} KB)")
    return path


if __name__ == "__main__":
    build_site()
