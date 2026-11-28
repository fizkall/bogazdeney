"""
Statik site üretici: deney kayıtlarından ``site/index.html`` (tek dosya, veri gömülü).

Site yalnızca kayıtlardaki GERÇEK verileri gösterir. Akışkan katmanı
``unavailable`` olan koşular haritada "veri yok" olarak görünür; hiçbir
değer doldurulmaz.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Dict, List

import numpy as np

from ..adapters.stations import STATIONS
from ..ecology import SPECIES
from ..ecology.breeding import BREEDING, breeding_layer, living_category
from ..fluid import _istanbul_month
from ..record import load_records
from ..solver import bosphorus_geometry
from .geo import AxisMapper

TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "site_template.html")
REPO_URL = "https://github.com/fizkall/bogazdeney"


def _local_maxima(a: np.ndarray, threshold: float, min_sep: int, k: int = 8) -> List[int]:
    idx: List[int] = []
    for i in np.argsort(-a):
        if not np.isfinite(a[i]) or a[i] < threshold:
            break
        if all(abs(i - j) >= min_sep for j in idx):
            idx.append(int(i))
        if len(idx) >= k:
            break
    return sorted(idx)


def geometry_payload(n_cells: int) -> dict:
    geo = bosphorus_geometry(n_cells)
    m = AxisMapper()
    shapes = m.cell_shapes(geo)
    labels = []
    for x0, name in geo.labels:
        lat, lon = m.latlon_at(x0 / geo.length)
        labels.append({"name": name, "lat": round(float(lat), 5), "lon": round(float(lon), 5),
                       "km": round(x0 / 1000, 2)})
    r5 = lambda v: round(float(v), 5)  # noqa: E731
    return {"n": geo.n_cells, "x_km": np.round(geo.x_centers / 1000, 3).tolist(),
            "width": np.round(geo.width_raw_cells, 0).tolist(),
            "geometry_source": getattr(geo, "source", ""),
            "poly": [[[r5(a), r5(b)] for a, b in s.polygon] for s in shapes],
            "center": [[r5(s.center[0]), r5(s.center[1])] for s in shapes],
            "seg": [[[r5(a), r5(b)] for a, b in s.segment] for s in shapes],
            "labels": labels}


def map_payload(rec: dict) -> dict:
    """Bir kaydın akışkan katmanından harita verisi (yalnızca kayıttaki değerler)."""
    F = rec["layers"]["bosphorus_fluid_habitat"]
    cells = F["cells"]
    n = len(cells)
    col = lambda k: [c.get(k) for c in cells]  # noqa: E731
    species = {}
    for k in SPECIES:
        if f"{k}_energy_cost" not in cells[0]:
            continue
        sh = np.array([np.nan if v is None else v for v in col(f"{k}_shelter")], float)
        br = (F.get("breeding") or {}).get(k)
        living = col(f"{k}_living")
        if living[0] is None:   # eski şema: yaşam sınıfı ve üreme göstergesi kayıttaki değerlerden türetilir
            living = living_category(col(f"{k}_hsi"), col(f"{k}_energy_cost"))
        if br is None and k in BREEDING:
            br = breeding_layer(k, col(f"{k}_energy_cost"), col(f"{k}_shelter"),
                                _istanbul_month(F["data"].get("retrieved_at")))
        species[k] = {"cost": col(f"{k}_energy_cost"), "hsi": col(f"{k}_hsi"),
                      "shelter": col(f"{k}_shelter"), "passable": col(f"{k}_passable"),
                      "living": living,
                      "breed_habitat": br["habitat_index"] if br else None,
                      "breed_info": br["info"] if br else None,
                      "refuges": _local_maxima(sh, 20.0, max(3, n // 15)),
                      "summary": F["summary"]["species"].get(k, {})}
    d = F["data"]
    return {"n": n, "status": F["status"], "data_status": d["status"],
            "month": _istanbul_month(d.get("retrieved_at")),
            "provenance": d["provenance"], "retrieved_at": d["retrieved_at"],
            "notes": d.get("notes", []), "missing_fields": d.get("missing_fields", []),
            "forcing": d.get("forcing"), "stations": d.get("stations", {}),
            "u": col("u_ms"), "h": col("depth_m"), "temp": col("sst_c"),
            "species": species}


def _clean(o):
    """NaN/Inf → None (JSON'da 'unavailable' olarak gösterilir)."""
    if isinstance(o, float):
        return o if np.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_clean(v) for v in o]
    return o


def build_site(runs_dir: str = "experiments", out_dir: str = "site", limit: int = 10,
               log=print) -> str:
    records = load_records(runs_dir, limit)
    maps: Dict[str, dict] = {}
    geoms: Dict[str, dict] = {}
    for r in records:
        F = r["layers"]["bosphorus_fluid_habitat"]
        if F.get("status") in {"ok", "partial"} and F.get("cells"):
            mp = map_payload(r)
            maps[r["run_id"]] = mp
            if str(mp["n"]) not in geoms:
                geoms[str(mp["n"])] = geometry_payload(mp["n"])
    if not geoms:
        geoms["150"] = geometry_payload(150)   # yalnızca kanal çizimi için (veri değil)

    slim = []
    for r in records:
        r = json.loads(json.dumps(r))
        F = r["layers"]["bosphorus_fluid_habitat"]
        F.pop("cells", None)
        Z = r["layers"]["riemann_zeta_experiment"]
        Z.pop("series", None)
        for v in (r.get("sensitivity") or {}).get("by_sampler", {}).values():
            v.pop("samples", None)
        r.pop("_files", None)
        slim.append(r)

    data = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "repo": REPO_URL,
        "geometry": geoms,
        "stations": [{"key": s.key, "name": s.name, "lat": s.lat, "lon": s.lon} for s in STATIONS],
        "species": {k: {"name": s.name_tr, "latin": s.latin, "group": s.group}
                    for k, s in SPECIES.items()},
        "maps": maps,
        "runs": slim,
    }
    data = _clean(data)
    with open(TEMPLATE, encoding="utf-8") as fh:
        tpl = fh.read()
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).replace("</", "<\\/")
    html = tpl.replace("/*__DATA__*/null", blob)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "index.html")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(html)
    log(f"site: {path} ({len(html) // 1024} KB, {len(records)} kayıt, {len(maps)} haritalı)")
    return path
