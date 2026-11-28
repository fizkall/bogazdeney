"""
Uçtan uca iş akışı: veri → sınır koşulu → 1D HLL çözücü → habitat → harita.

    from pipeline import run_pipeline
    out = run_pipeline(species="lufer", mode="auto", scenario="kuvvetli_poyraz")
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from adapters import Conditions, get_conditions
from ecology import HabitatResult, compute_all_species, get_species
from solver import SimulationResult, bosphorus_geometry, run_bosphorus
from viz.geo import AxisMapper


@dataclass
class PipelineOutput:
    conditions: Conditions
    simulation: SimulationResult
    habitats: Dict[str, HabitatResult]
    selected_species: str
    files: Dict[str, str]


def run_pipeline(species: str = "lufer", mode: str = "auto",
                 scenario: str = "sakin_sonbahar", behaviour: str = "hold",
                 n_cells: int = 200, hours: float = 12.0, manning_n: float = 0.025,
                 out_dir: Optional[str] = "output", make_map: bool = True,
                 make_plot: bool = True) -> PipelineOutput:
    sp = get_species(species)
    cond = get_conditions(mode=mode, scenario=scenario)
    fc = cond.forcing

    geo = bosphorus_geometry(n_cells)
    sim = run_bosphorus(eta_north=fc.eta_north, eta_south=fc.eta_south,
                        n_cells=n_cells, t_end=hours * 3600.0, n_snapshots=12,
                        manning_n=manning_n, wind_stress=fc.wind_stress_pa, geometry=geo)
    f = sim.final()

    frac = (geo.x_centers - geo.x_faces[0]) / geo.length
    temp = cond.temperature_profile(frac)
    lat, lon = AxisMapper().latlon_at(frac)
    habitats = compute_all_species(f["x"], f["u"], f["h"], geo.width_cells, temp,
                                   behaviour=behaviour, lat=lat, lon=lon)

    files: Dict[str, str] = {}
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        tag = f"{cond.scenario or 'canli'}_{sp.key}"
        p = os.path.join(out_dir, f"habitat_{tag}.json")
        habitats[sp.key].to_json(p); files["habitat_json"] = p
        p = os.path.join(out_dir, f"conditions_{tag}.json")
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(cond.to_dict(), fh, ensure_ascii=False, indent=2)
        files["conditions_json"] = p
        if make_map:
            from viz import build_map
            p = os.path.join(out_dir, f"harita_{tag}.html")
            build_map(sim, habitats, sp.key, cond, out_path=p); files["map_html"] = p
        if make_plot:
            p = os.path.join(out_dir, f"profil_{tag}.png")
            _profile_plot(sim, habitats, sp.key, cond, p); files["profile_png"] = p
    return PipelineOutput(cond, sim, habitats, sp.key, files)


def _profile_plot(sim, habitats, key, cond, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = sim.x / 1000; f = sim.final(); sel = habitats[key]
    fig, ax = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True, constrained_layout=True)
    ax[0].plot(x, f["u"], "k-"); ax[0].axhline(0, color="grey", lw=0.8)
    ax[0].set_ylabel("u [m/s] (+güneye)")
    ax[0].set_title(f"{cond.forcing.explanation}", fontsize=9)
    for k, r in habitats.items():
        ax[1].plot(x, r.array("energy_cost"), lw=2 if k == key else 1,
                   label=r.species.name_tr)
    ax[1].set_ylabel("Enerji maliyeti"); ax[1].legend(ncol=5, fontsize=8)
    ax[2].plot(x, sel.array("hsi"), label=f"HUS — {sel.species.name_tr}", color="tab:green")
    ax[2].fill_between(x, 0, sel.array("shelter"), color="tab:purple", alpha=0.3,
                       label="Sığınak potansiyeli")
    ax[2].set_ylabel("Skor (0–100)"); ax[2].set_xlabel("Karadeniz → Marmara [km]")
    ax[2].legend(fontsize=8)
    for a in ax:
        a.grid(alpha=0.3)
    fig.savefig(path, dpi=120); plt.close(fig)
