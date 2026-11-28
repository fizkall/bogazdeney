"""
Deney koşucusu: iki bağımsız gerçek veri akışını tek ``run_id`` altında birleştirir.

    A · bosphorus_fluid_habitat  – Open-Meteo (canlı / kayıtlı) → 1D HLL → habitat
    B · riemann_zeta_experiment  – mpmath.zetazero sıfırları → ardışık farklar → kontroller

Katmanlar birbirini beklemez ve birbirine veri aktarmaz (isteğe bağlı hassasiyet
taraması hariç: orada zeta sıfırları yalnızca deterministik örnekleme dizisi
kaynağıdır). Bir katman başarısız olursa diğeri yine kaydedilir.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Callable, Optional

from . import __version__
from . import zeta as zm
from .adapters import OpenMeteoClient, get_conditions
from .fluid import fluid_layer, sensitivity_sweep
from .record import build_record, make_run_id, write_outputs


@dataclass
class RunConfig:
    species: str = "lufer"
    mode: str = "auto"                 # auto | live | cache
    cache_dir: Optional[str] = None
    n_cells: int = 150
    hours: float = 12.0
    n_zeros: int = 300
    zeros_file: Optional[str] = None
    recompute_zeros: bool = False
    sweep_samples: int = 0             # 0 = tarama yok
    sweep_cells: int = 80
    sweep_hours: float = 8.0


def run(cfg: RunConfig, out_dir: str = "experiments",
        client: Optional[OpenMeteoClient] = None,
        log: Callable[[str], None] = print) -> dict:
    when = datetime.now(timezone.utc).replace(microsecond=0)
    run_id = make_run_id(asdict(cfg), when)
    ts = when.isoformat()

    log(f"[{run_id}] A · gerçek koşullar ({cfg.mode})…")
    cond = get_conditions(cfg.mode, client=client, cache_dir=cfg.cache_dir)
    log(f"[{run_id}]     veri: {cond.status} — {cond.provenance}")
    fluid = fluid_layer(cond, cfg.n_cells, cfg.hours)
    log(f"[{run_id}]     akışkan katmanı: {fluid['status']}")

    log(f"[{run_id}] B · zeta sıfırları ({cfg.n_zeros})…")
    zeta, zs = zm.zeta_layer(cfg.n_zeros, cfg.zeros_file,
                             sample_n=cfg.sweep_samples or 16, recompute=cfg.recompute_zeros)
    log(f"[{run_id}]     zeta katmanı: {zeta['status']}")

    sweep = None
    if cfg.sweep_samples:
        log(f"[{run_id}] hassasiyet taraması ({cfg.sweep_samples} örnek)…")
        sweep = sensitivity_sweep(cond, None if zs is None else zs.t, cfg.species,
                                  cfg.sweep_samples, cfg.sweep_cells, cfg.sweep_hours)

    rec = build_record(run_id, ts, asdict(cfg), fluid, zeta, sweep, __version__)
    files = write_outputs(rec, out_dir)
    rec["_files"] = files
    s = rec["summary"]
    log(f"[{run_id}] kaydedildi → {files['record_json']}  "
        f"({s['checks_passed']}/{s['checks_total']} kontrol geçti; "
        f"akışkan={s['fluid_status']}, zeta={s['zeta_status']})")
    return rec
