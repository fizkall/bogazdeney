"""
Deney koşucusu: iki bağımsız katmanı tek ``run_id`` altında çalıştırıp kaydeder.

    Katman A — bosphorus_fluid_habitat
        Open-Meteo (canlı → kayıtlı önbellek → [izin varsa] sentetik senaryo)
        → rüzgâr parametrizasyonu → 1D HLL çözücü → tür bazlı habitat
        → akışkan değişmez kontrolleri
        → deterministik hassasiyet taraması (Halton ve zeta-Kronecker örnekleyicileri)

    Katman B — riemann_zeta_experiment
        gerçek zeta sıfırları (mpmath / dosya) → aralık istatistikleri
        → değişmez kontrolleri → örnekleyici sapma karşılaştırması

ÖNEMLİ: Katmanlar arasında fiziksel bir bağ YOKTUR. Zeta sıfırları yalnızca
hassasiyet taramasında deterministik bir "örnekleme dizisi" kaynağı olarak
denenir ve standart Halton dizisiyle dürüstçe kıyaslanır.

Kullanım:
    python src/experiment_runner.py --species lufer               # gerçek veri yoksa durur
    python src/experiment_runner.py --allow-synthetic --scenario kuvvetli_poyraz
    python src/experiment_runner.py --samples 16 --zeros 300 --site
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from adapters import NoRealDataError, get_conditions, wind_to_boundary  # noqa: E402
from adapters.provider import Conditions, mean_wind  # noqa: E402
from ecology import SPECIES, compute_all_species, compute_habitat, get_species  # noqa: E402
from solver import (BoundaryCondition, ShallowWater1D, SolverConfig,  # noqa: E402
                    bosphorus_geometry, from_functions, run_bosphorus)
from viz.geo import AxisMapper  # noqa: E402
import zeta_module as zm  # noqa: E402

SCHEMA_VERSION = "1.0"
EXPERIMENT_DIR = os.path.join(ROOT, "experiments")

#: Hassasiyet taraması parametre aralıkları
SWEEP_BOUNDS: Dict[str, List[float]] = {
    "manning_n": [0.018, 0.035],        # taban pürüzlülüğü
    "base_delta_eta": [0.25, 0.50],     # rüzgârsız Karadeniz–Marmara seviye farkı [m]
    "setup_coeff": [0.5, 1.5],          # rüzgâr yığılma katsayısı K [m/Pa]
    "temp_offset": [-2.0, 2.0],         # SST belirsizliği [°C]
}


@dataclass
class RunConfig:
    species: str = "lufer"
    mode: str = "auto"
    scenario: str = "sakin_sonbahar"
    allow_synthetic: bool = False
    n_cells: int = 150
    hours: float = 12.0
    n_zeros: int = 300
    zeros_file: Optional[str] = None
    sweep_samples: int = 16
    sweep_cells: int = 80
    sweep_hours: float = 8.0
    samplers: tuple = ("halton", "zeta_kronecker")


# ------------------------------------------------------------- yardımcılar
def make_run_id(cfg: RunConfig, when: datetime) -> str:
    h = hashlib.sha1(json.dumps(asdict(cfg), sort_keys=True, default=str).encode()).hexdigest()
    return f"{when.strftime('%Y%m%dT%H%M%SZ')}_{h[:8]}"


def _jsonable(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _check(name: str, passed, value, detail: str) -> dict:
    return zm.Check(name, passed, value, detail).to_dict()


# --------------------------------------------------------- akışkan katman
def fluid_invariant_checks(sim, cfg: RunConfig) -> List[dict]:
    """Çözücünün temel değişmezleri: denge, korunum, pozitiflik, kararlı hal."""
    out = []
    # 1) Durgun göl (well-balanced): değişken B ve z_b ile hız sıfır kalmalı
    geo = from_functions(8000, 60, lambda x: 900 + 500 * np.sin(x / 1300) ** 2,
                         lambda x: -45 - 30 * np.exp(-((x - 4000) / 900) ** 2))
    s = ShallowWater1D(geo, BoundaryCondition("wall"), BoundaryCondition("wall"),
                       SolverConfig(manning_n=0.0))
    s.set_initial(eta=0.0); s.run(300.0, 1)
    umax = float(np.max(np.abs(s.velocity())))
    out.append(_check("well_balanced_lake_at_rest", umax < 1e-10, umax,
                      "durgun su + değişken B(x), z_b(x): max|u| < 1e-10"))
    # 2) Kapalı kanalda kütle korunumu
    geo2 = bosphorus_geometry(60)
    s2 = ShallowWater1D(geo2, BoundaryCondition("wall"), BoundaryCondition("wall"),
                        SolverConfig(manning_n=0.025))
    s2.set_initial(eta=0.3 * np.exp(-((geo2.x_centers - 15000) / 3000) ** 2))
    v0 = s2.total_volume(); s2.run(900.0, 1)
    rel = abs(s2.total_volume() - v0) / v0
    out.append(_check("mass_conservation_closed", rel < 1e-12, rel,
                      "duvarlı kanalda toplam hacim göreli değişimi < 1e-12"))
    # 3) Ana koşu: pozitiflik, sonluluk, kararlı hal
    h = sim.h[-1]; u = sim.u[-1]
    out.append(_check("positivity", bool(np.all(h >= 0)), float(h.min()), "tüm hücrelerde h ≥ 0"))
    out.append(_check("finite", bool(np.all(np.isfinite(u)) and np.all(np.isfinite(h))),
                      int(np.size(u)), "NaN/Inf yok"))
    dq = float(np.max(np.abs(sim.discharge[-1] - sim.discharge[-2]))
               / max(np.mean(np.abs(sim.discharge[-1])), 1e-9))
    out.append(_check("steady_state", dq < 1e-2, dq,
                      "son iki anlık görüntü arasında göreli debi değişimi < %1"))
    out.append(_check("cfl_setting", True, 0.45,
                      f"dinamik CFL=0.45; dt ∈ [{sim.dt_min:.3f}, {sim.dt_max:.3f}] s, "
                      f"{sim.n_steps} adım"))
    return out


def _forcing_from(cond: Conditions, base_delta_eta: float, setup_coeff: float):
    obs = cond.stations.values()
    ws, wd = mean_wind([o.wind_speed_ms for o in obs], [o.wind_direction_deg for o in obs])
    return wind_to_boundary(ws, wd, base_delta_eta=base_delta_eta,
                            setup_coeff_m_per_pa=setup_coeff)


def sensitivity_sweep(cond: Conditions, cfg: RunConfig, zeros: np.ndarray) -> dict:
    """Deterministik hassasiyet taraması; her örnekleyici için standart regresyon katsayıları."""
    sp = get_species(cfg.species)
    geo = bosphorus_geometry(cfg.sweep_cells)
    frac = (geo.x_centers - geo.x_faces[0]) / geo.length
    T0 = cond.temperature_profile(frac)
    names = list(SWEEP_BOUNDS)
    results = {}
    for sampler in cfg.samplers:
        if sampler == "halton":
            u = zm.halton(cfg.sweep_samples, len(names))
        elif sampler == "zeta_kronecker":
            u = zm.zeta_kronecker(zeros, cfg.sweep_samples, len(names))
        else:
            raise ValueError(sampler)
        samples = zm.scale_samples(u, SWEEP_BOUNDS)
        rows = []
        t0 = time.time()
        for p in samples:
            fc = _forcing_from(cond, p["base_delta_eta"], p["setup_coeff"])
            sim = run_bosphorus(eta_north=fc.eta_north, eta_south=fc.eta_south,
                                n_cells=cfg.sweep_cells, t_end=cfg.sweep_hours * 3600,
                                n_snapshots=2, manning_n=p["manning_n"],
                                wind_stress=fc.wind_stress_pa, geometry=geo)
            f = sim.final()
            hab = compute_habitat(f["x"], f["u"], f["h"], geo.width_cells,
                                  T0 + p["temp_offset"], sp)
            rows.append({**p, "u_max_abs": float(np.max(np.abs(f["u"]))),
                         "q_mean": float(np.mean(f["Q"])),
                         "hsi_mean": float(hab.array("hsi").mean()),
                         "impassable_frac": float(np.mean(~np.array(
                             [c.passable for c in hab.cells])))})
        results[sampler] = {"samples": rows, "src": _src(rows, names),
                            "unit_cube": u.round(6).tolist(),
                            "l2_star_discrepancy": zm.l2_star_discrepancy(u),
                            "elapsed_s": round(time.time() - t0, 2)}
    return {"bounds": SWEEP_BOUNDS, "outputs": ["u_max_abs", "q_mean", "hsi_mean",
                                                 "impassable_frac"],
            "species": sp.key, "n_samples": cfg.sweep_samples,
            "cells": cfg.sweep_cells, "hours": cfg.sweep_hours, "by_sampler": results,
            "agreement": _agreement(results)}


def _src(rows: List[dict], names: List[str]) -> Dict[str, Dict[str, float]]:
    """Standartlaştırılmış regresyon katsayıları (SRC) + R²."""
    X = np.array([[r[n] for n in names] for r in rows])
    Xs = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
    A = np.column_stack([np.ones(len(rows)), Xs])
    out = {}
    for y_name in ("u_max_abs", "q_mean", "hsi_mean", "impassable_frac"):
        y = np.array([r[y_name] for r in rows])
        if y.std() == 0:
            out[y_name] = {**{n: 0.0 for n in names}, "r2": 0.0}
            continue
        ys = (y - y.mean()) / y.std()
        coef, *_ = np.linalg.lstsq(A, ys, rcond=None)
        r2 = 1 - np.sum((ys - A @ coef) ** 2) / np.sum(ys ** 2)
        out[y_name] = {**{n: float(c) for n, c in zip(names, coef[1:])}, "r2": float(r2)}
    return out


def _agreement(results: dict) -> dict:
    """İki örnekleyicinin SRC tahminleri arasındaki en büyük mutlak fark."""
    if not {"halton", "zeta_kronecker"} <= set(results):
        return {}
    a, b = results["halton"]["src"], results["zeta_kronecker"]["src"]
    return {y: float(max(abs(a[y][k] - b[y][k]) for k in a[y] if k != "r2")) for y in a}


def fluid_layer(cfg: RunConfig) -> tuple:
    cond = get_conditions(mode=cfg.mode, scenario=cfg.scenario,
                          allow_synthetic=cfg.allow_synthetic)
    fc = cond.forcing
    geo = bosphorus_geometry(cfg.n_cells)
    sim = run_bosphorus(eta_north=fc.eta_north, eta_south=fc.eta_south, n_cells=cfg.n_cells,
                        t_end=cfg.hours * 3600, n_snapshots=12,
                        wind_stress=fc.wind_stress_pa, geometry=geo)
    f = sim.final()
    frac = (geo.x_centers - geo.x_faces[0]) / geo.length
    temp = cond.temperature_profile(frac)
    lat, lon = AxisMapper().latlon_at(frac)
    habitats = compute_all_species(f["x"], f["u"], f["h"], geo.width_cells, temp,
                                   lat=lat, lon=lon)
    layer = {
        "layer": "bosphorus_fluid_habitat",
        "data": cond.to_dict(),
        "solver": {"scheme": "1D FV, HLL + hidrostatik yeniden yapılandırma, SSP-RK2",
                   "cfl": 0.45, "n_cells": cfg.n_cells, "spinup_hours": cfg.hours,
                   "n_steps": sim.n_steps, "dt_min": sim.dt_min, "dt_max": sim.dt_max},
        "summary": {"u_min": float(f["u"].min()), "u_max": float(f["u"].max()),
                    "q_mean": float(np.mean(f["Q"])),
                    "species": {k: r.summary() for k, r in habitats.items()}},
        "profile": {"x_km": (f["x"] / 1000).round(3).tolist(),
                    "u": f["u"].round(4).tolist(), "h": f["h"].round(3).tolist(),
                    "width": geo.width_cells.round(1).tolist(),
                    "temperature": np.round(temp, 2).tolist()},
        "checks": fluid_invariant_checks(sim, cfg),
    }
    return layer, cond, sim, habitats


# ------------------------------------------------------------------ ana
def run_experiment(cfg: RunConfig, out_dir: str = EXPERIMENT_DIR,
                   log=print) -> dict:
    when = datetime.now(timezone.utc).replace(microsecond=0)
    run_id = make_run_id(cfg, when)
    log(f"[{run_id}] zeta katmanı: {cfg.n_zeros} sıfır…")
    zeta, zs = zm.zeta_layer(cfg.n_zeros, cfg.zeros_file, cfg.sweep_samples,
                             len(SWEEP_BOUNDS))
    log(f"[{run_id}] akışkan + habitat katmanı…")
    fluid, cond, sim, habitats = fluid_layer(cfg)
    log(f"[{run_id}] veri kökeni: {cond.provenance}")
    log(f"[{run_id}] hassasiyet taraması ({cfg.sweep_samples} örnek × {len(cfg.samplers)})…")
    fluid["sensitivity"] = sensitivity_sweep(cond, cfg, zs.t)

    all_checks = fluid["checks"] + zeta["checks"]
    record = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "timestamp": when.isoformat(),
        "config": asdict(cfg),
        "data_is_real": cond.is_real,
        "disclaimer": ("Akışkan/habitat katmanı ile zeta katmanı arasında fiziksel bir "
                       "ilişki yoktur; yalnızca aynı deney kaydını paylaşırlar."),
        "layers": {"bosphorus_fluid_habitat": fluid, "riemann_zeta_experiment": zeta},
        "summary": {"checks_passed": sum(c["passed"] for c in all_checks),
                    "checks_total": len(all_checks),
                    "data_provenance": cond.provenance},
    }
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"run_{run_id}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(record, fh, ensure_ascii=False, indent=1, default=_jsonable)
    record["_path"] = path
    log(f"[{run_id}] kaydedildi: {path}  "
        f"({record['summary']['checks_passed']}/{record['summary']['checks_total']} kontrol geçti)")
    return record


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--species", default="lufer", choices=sorted(SPECIES))
    p.add_argument("--mode", default="auto", choices=["auto", "live", "cache", "offline"])
    p.add_argument("--scenario", default="sakin_sonbahar")
    p.add_argument("--allow-synthetic", action="store_true",
                   help="gerçek veri yoksa açıkça etiketli sentetik senaryoya izin ver")
    p.add_argument("--zeros", type=int, default=300)
    p.add_argument("--zeros-file", default=None, help="satır başına bir t_n (ör. Odlyzko)")
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--cells", type=int, default=150)
    p.add_argument("--hours", type=float, default=12.0)
    p.add_argument("--out", default=EXPERIMENT_DIR)
    p.add_argument("--site", action="store_true", help="koşudan sonra site/ klasörünü yeniden üret")
    a = p.parse_args(argv)
    cfg = RunConfig(species=a.species, mode=a.mode, scenario=a.scenario,
                    allow_synthetic=a.allow_synthetic or a.mode == "offline",
                    n_cells=a.cells, hours=a.hours, n_zeros=a.zeros,
                    zeros_file=a.zeros_file, sweep_samples=a.samples)
    try:
        run_experiment(cfg, a.out)
    except NoRealDataError as exc:
        print(f"HATA: {exc}", file=sys.stderr)
        return 2
    if a.site:
        from viz.site import build_site
        print("site:", build_site())
    return 0


if __name__ == "__main__":
    sys.exit(main())
