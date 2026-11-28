"""
Boğaz akışkan + habitat katmanı (``bosphorus_fluid_habitat``).

Akış: gerçek koşullar (Open-Meteo canlı / kayıtlı önbellek) → rüzgârdan sınır
koşulu → 1D HLL çözücü → tür bazlı enerji maliyeti, sığınak ve habitat endeksi.

Veri yoksa hiçbir şey uydurulmaz:
  * koşullar alınamazsa veya rüzgâr yoksa → katman ``status="unavailable"``
  * SST yoksa → akıntı, enerji maliyeti ve sığınak hesaplanır; sıcaklık
    uygunluğu ve habitat skoru (HUS) ``unavailable`` olur.
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional

import numpy as np

from .adapters.provider import Conditions
from .adapters.wind_forcing import mean_wind, wind_to_boundary
from .ecology import SPECIES, compute_all_species, compute_habitat, get_species
from .ecology.breeding import BREEDING, breeding_layer, living_category
from .solver import (BoundaryCondition, ShallowWater1D, SolverConfig, bosphorus_geometry,
                     from_functions, run_bosphorus)
from .solver.bosphorus_data import BOSPHORUS_KNOTS
from .viz.geo import AxisMapper
from . import zeta as zm

#: Hassasiyet taraması parametre aralıkları (model belirsizliği; veri değil)
SWEEP_BOUNDS: Dict[str, List[float]] = {
    "manning_n": [0.018, 0.035],
    "base_delta_eta": [0.25, 0.50],
    "setup_coeff": [0.5, 1.5],
    "temp_offset": [-2.0, 2.0],
}

MODEL_PARAMETERS_NOTE = (
    "Kanal geometrisi (genişlik/batimetri) ve tür parametreleri yayımlanmış kaba "
    "büyüklüklerden türetilmiş yaklaşık MODEL PARAMETRELERİDİR; ölçüm verisi değildir.")


def _istanbul_month(iso: Optional[str]) -> int:
    """Verinin çekildiği anın İstanbul saatine göre ayı."""
    from datetime import datetime, timedelta, timezone
    try:
        t = datetime.fromisoformat(iso) if iso else datetime.now(timezone.utc)
    except ValueError:
        t = datetime.now(timezone.utc)
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    return (t.astimezone(timezone(timedelta(hours=3)))).month   # Türkiye: sabit UTC+3


def _check(name, passed, value, detail) -> dict:
    return zm.Check(name, passed, value, detail).to_dict()


def solver_selftests() -> List[dict]:
    """Çözücünün analitik doğrulamaları (veriye bağlı değil)."""
    out = []
    geo = from_functions(8000, 60, lambda x: 900 + 500 * np.sin(x / 1300) ** 2,
                         lambda x: -45 - 30 * np.exp(-((x - 4000) / 900) ** 2))
    s = ShallowWater1D(geo, BoundaryCondition("wall"), BoundaryCondition("wall"),
                       SolverConfig(manning_n=0.0))
    s.set_initial(eta=0.0); s.run(300.0, 1)
    umax = float(np.max(np.abs(s.velocity())))
    out.append(_check("selftest_well_balanced", umax < 1e-10, umax,
                      "durgun su + değişken B(x), z_b(x): max|u| < 1e-10"))
    geo2 = bosphorus_geometry(60)
    s2 = ShallowWater1D(geo2, BoundaryCondition("wall"), BoundaryCondition("wall"),
                        SolverConfig(manning_n=0.025))
    s2.set_initial(eta=0.3 * np.exp(-((geo2.x_centers - 15000) / 3000) ** 2))
    v0 = s2.total_volume(); s2.run(900.0, 1)
    rel = abs(s2.total_volume() - v0) / v0
    out.append(_check("selftest_mass_conservation", rel < 1e-12, rel,
                      "duvarlı kanalda toplam hacim göreli değişimi < 1e-12"))
    return out


def run_checks(sim) -> List[dict]:
    h, u = sim.h[-1], sim.u[-1]
    dq = float(np.max(np.abs(sim.discharge[-1] - sim.discharge[-2]))
               / max(np.mean(np.abs(sim.discharge[-1])), 1e-9))
    return [
        _check("positivity", bool(np.all(h >= 0)), float(h.min()), "tüm hücrelerde h ≥ 0"),
        _check("finite", bool(np.all(np.isfinite(u)) and np.all(np.isfinite(h))),
               int(u.size), "NaN/Inf yok"),
        _check("steady_state", dq < 1e-2, dq, "son iki anlık görüntüde göreli debi değişimi < %1"),
    ]


def fluid_layer(cond: Conditions, n_cells: int = 150, hours: float = 12.0,
                selftests: bool = True) -> dict:
    """Katmanı hesapla; veri yoksa ``unavailable`` kaydı döndür."""
    base = {"layer": "bosphorus_fluid_habitat", "data": cond.to_dict(),
            "model_parameters_note": MODEL_PARAMETERS_NOTE}
    if not cond.available:
        return {**base, "status": "unavailable",
                "reason": "Open-Meteo canlı yanıtı ve kayıtlı önbellek yok.",
                "checks": solver_selftests() if selftests else []}
    if cond.forcing is None:
        return {**base, "status": "unavailable",
                "reason": "Rüzgâr verisi yok; sınır koşulu hesaplanamadı.",
                "checks": solver_selftests() if selftests else []}

    fc = cond.forcing
    geo = bosphorus_geometry(n_cells)
    sim = run_bosphorus(eta_north=fc.eta_north, eta_south=fc.eta_south, n_cells=n_cells,
                        t_end=hours * 3600, n_snapshots=12, wind_stress=fc.wind_stress_pa,
                        geometry=geo)
    f = sim.final()
    frac = (geo.x_centers - geo.x_faces[0]) / geo.length
    temp = cond.temperature_profile(frac)
    lat, lon = AxisMapper().latlon_at(frac)
    # sığınak/koy hesabı GERÇEK kıyı genişliğiyle (akış genişliği yumuşatılmıştır)
    habitats = compute_all_species(f["x"], f["u"], f["h"], geo.width_raw_cells, temp,
                                   lat=lat, lon=lon)
    hsi_ok = temp is not None
    month = _istanbul_month(cond.retrieved_at)
    breeding = {k: breeding_layer(k, r.array("energy_cost"), r.array("shelter"), month)
                for k, r in habitats.items() if k in BREEDING}
    living = {k: living_category([c.hsi for c in r.cells], [c.energy_cost for c in r.cells])
              for k, r in habitats.items()}
    cells = []
    for i in range(n_cells):
        row = {"index": i, "x_km": round(float(f["x"][i]) / 1000, 4),
               "lat": round(float(lat[i]), 6), "lon": round(float(lon[i]), 6),
               "width_m": round(float(geo.width_raw_cells[i]), 2),
               "flow_width_m": round(float(geo.width_cells[i]), 2),
               "bed_m": round(float(geo.bed_cells[i]), 2),
               "depth_m": round(float(f["h"][i]), 4), "u_ms": round(float(f["u"][i]), 5),
               "discharge_m3s": round(float(f["Q"][i]), 2),
               "sst_c": None if temp is None else round(float(temp[i]), 3)}
        for k, r in habitats.items():
            c = r.cells[i]
            row[f"{k}_energy_cost"] = c.energy_cost
            row[f"{k}_shelter"] = c.shelter
            row[f"{k}_hsi"] = c.hsi
            row[f"{k}_passable"] = c.passable
            row[f"{k}_living"] = living[k][i]
            if k in breeding:
                row[f"{k}_breeding_now"] = breeding[k]["now_index"][i]
        cells.append(row)

    return {
        **base, "status": "ok" if hsi_ok else "partial",
        "unavailable_metrics": [] if hsi_ok else ["sst_c", "temperature_suitability", "hsi"],
        "flow_width_note": ("Çözücü ~3 km pencereyle yumuşatılmış akış genişliği kullanır; "
                            "width_m gerçek kıyıdan ölçülen genişliktir (koylar dahil)."),
        "temperature_method": ("istasyon SST değerlerinin eksen boyunca doğrusal enterpolasyonu"
                               if hsi_ok else "unavailable (SST yok)"),
        "solver": {"scheme": "1D FV, HLL + hidrostatik yeniden yapılandırma, SSP-RK2",
                   "cfl": 0.45, "n_cells": n_cells, "spinup_hours": hours,
                   "n_steps": sim.n_steps, "dt_min": sim.dt_min, "dt_max": sim.dt_max,
                   "eta_north_m": fc.eta_north, "eta_south_m": fc.eta_south,
                   "wind_stress_pa": fc.wind_stress_pa},
        "summary": {"u_min": float(f["u"].min()), "u_max": float(f["u"].max()),
                    "q_mean": float(np.mean(f["Q"])),
                    "species": {k: r.summary() for k, r in habitats.items()}},
        "species_parameters": {k: s.to_dict() for k, s in SPECIES.items()},
        "breeding": {k: {kk: vv for kk, vv in b.items() if kk != "now_index"}
                     for k, b in breeding.items()},
        "breeding_note": ("Üreme ayları yayımlanmış çalışmalardan; harita göstergesi "
                          "(sakin su + sığınak) × mevsim katsayısı basit bir MODEL "
                          "göstergesidir, gözlenmiş yumurtlama alanı değildir."),
        "cells": cells,
        "checks": (solver_selftests() if selftests else []) + run_checks(sim),
    }


# ------------------------------------------------------------ hassasiyet
def _src(rows: List[dict], names: List[str], outputs: List[str]) -> Dict[str, dict]:
    """Standartlaştırılmış regresyon katsayıları (SRC) + R²."""
    X = np.array([[r[n] for n in names] for r in rows])
    Xs = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
    A = np.column_stack([np.ones(len(rows)), Xs])
    out = {}
    for y_name in outputs:
        y = np.array([r[y_name] for r in rows], dtype=float)
        if np.any(~np.isfinite(y)) or y.std() == 0:
            out[y_name] = None
            continue
        ys = (y - y.mean()) / y.std()
        coef, *_ = np.linalg.lstsq(A, ys, rcond=None)
        r2 = 1 - np.sum((ys - A @ coef) ** 2) / np.sum(ys ** 2)
        out[y_name] = {**{n: float(c) for n, c in zip(names, coef[1:])}, "r2": float(r2)}
    return out


def sensitivity_sweep(cond: Conditions, zeros: Optional[np.ndarray], species: str,
                      n_samples: int = 16, n_cells: int = 80, hours: float = 8.0) -> dict:
    """Deterministik model-belirsizlik taraması (Halton ve varsa zeta-Kronecker).

    Gerçek koşullar etrafında MODEL parametrelerini (pürüzlülük, taban Δη, rüzgâr
    katsayısı, SST belirsizliği) değiştirir; yeni gözlem verisi üretmez.
    """
    if not cond.available or cond.forcing is None:
        return {"status": "unavailable", "reason": "gerçek koşullar yok"}
    sp = get_species(species)
    geo = bosphorus_geometry(n_cells)
    frac = (geo.x_centers - geo.x_faces[0]) / geo.length
    T0 = cond.temperature_profile(frac)
    obs = list(cond.stations.values())
    usable = [(o.wind_speed_ms, o.wind_direction_deg) for o in obs
              if o.wind_speed_ms is not None and o.wind_direction_deg is not None]
    ws, wd = mean_wind([a for a, _ in usable], [b for _, b in usable])
    names = list(SWEEP_BOUNDS)
    outputs = ["u_max_abs", "q_mean", "hsi_mean", "impassable_frac"]
    samplers = {"halton": zm.halton(n_samples, len(names))}
    if zeros is not None and len(zeros) >= n_samples:
        samplers["zeta_kronecker"] = zm.zeta_kronecker(zeros, n_samples, len(names))
    results = {}
    for name, u in samplers.items():
        rows, t0 = [], time.time()
        for p in zm.scale_samples(u, SWEEP_BOUNDS):
            fc = wind_to_boundary(ws, wd, base_delta_eta=p["base_delta_eta"],
                                  setup_coeff_m_per_pa=p["setup_coeff"])
            sim = run_bosphorus(eta_north=fc.eta_north, eta_south=fc.eta_south,
                                n_cells=n_cells, t_end=hours * 3600, n_snapshots=2,
                                manning_n=p["manning_n"], wind_stress=fc.wind_stress_pa,
                                geometry=geo)
            f = sim.final()
            hab = compute_habitat(f["x"], f["u"], f["h"], geo.width_raw_cells,
                                  None if T0 is None else T0 + p["temp_offset"], sp)
            rows.append({**p, "u_max_abs": float(np.max(np.abs(f["u"]))),
                         "q_mean": float(np.mean(f["Q"])),
                         "hsi_mean": (float(np.nanmean(hab.array("hsi")))
                                      if hab.hsi_available else None),
                         "impassable_frac": float(np.mean([not c.passable for c in hab.cells]))})
        results[name] = {"samples": rows, "src": _src(rows, names, outputs),
                         "l2_star_discrepancy": zm.l2_star_discrepancy(u),
                         "elapsed_s": round(time.time() - t0, 2)}
    agree = {}
    if {"halton", "zeta_kronecker"} <= set(results):
        for y in outputs:
            a, b = results["halton"]["src"][y], results["zeta_kronecker"]["src"][y]
            agree[y] = (None if a is None or b is None
                        else float(max(abs(a[k] - b[k]) for k in names)))
    return {"status": "ok", "bounds": SWEEP_BOUNDS, "outputs": outputs, "species": sp.key,
            "n_samples": n_samples, "cells": n_cells, "hours": hours,
            "by_sampler": results, "agreement": agree,
            "note": "Model parametresi taraması; gözlem verisi üretmez."}
