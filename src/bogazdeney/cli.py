"""
Komut satırı arayüzü.

    bogazdeney run   [--species lufer] [--mode auto|live|cache] [--zeros 300] [--sweep 16]
    bogazdeney site  [--runs experiments] [--out site]
    bogazdeney lean  [--zeros 300] [--n 30] [--out proofs/invariants_check.lean]
    bogazdeney species

Çıkış kodları (run): 0 = her iki katman ok/partial, 3 = en az bir katman unavailable,
1 = beklenmeyen hata. ``unavailable`` bir hata değil, dürüst bir kayıttır; CI'da
ayırt edebilmek için ayrı kodla döner.
"""
from __future__ import annotations

import argparse
import sys

from .ecology import SPECIES


def _cmd_run(a) -> int:
    from .runner import RunConfig, run
    cfg = RunConfig(species=a.species, mode=a.mode, cache_dir=a.cache_dir, n_cells=a.cells,
                    hours=a.hours, n_zeros=a.zeros, zeros_file=a.zeros_file,
                    recompute_zeros=a.recompute_zeros, sweep_samples=a.sweep)
    rec = run(cfg, a.out)
    if a.site:
        from .viz.site import build_site
        build_site(runs_dir=a.out, out_dir=a.site_out)
    s = rec["summary"]
    return 0 if {s["fluid_status"], s["zeta_status"]} <= {"ok", "partial"} else 3


def _cmd_site(a) -> int:
    from .viz.site import build_site
    build_site(runs_dir=a.runs, out_dir=a.out)
    return 0


def _cmd_lean(a) -> int:
    from . import zeta
    print(zeta.export_lean_invariants(zeta.load_zeros(a.zeros), n=a.n, path=a.out))
    return 0


def _cmd_species(a) -> int:
    for k, s in SPECIES.items():
        print(f"{k:10s} {s.name_tr} ({s.latin}) — {s.group}; U_s={s.sustained_speed} m/s, "
              f"U_b={s.burst_speed} m/s, T_opt={s.temp_opt_min}–{s.temp_opt_max} °C")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bogazdeney", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="iki katmanı tek run_id altında çalıştır ve kaydet")
    r.add_argument("--species", default="lufer", choices=sorted(SPECIES))
    r.add_argument("--mode", default="auto", choices=["auto", "live", "cache"])
    r.add_argument("--cache-dir", default=None, help="Open-Meteo/zeta önbellek klasörü")
    r.add_argument("--cells", type=int, default=150)
    r.add_argument("--hours", type=float, default=12.0, help="çözücü spin-up süresi")
    r.add_argument("--zeros", type=int, default=300)
    r.add_argument("--zeros-file", default=None, help="satır başına bir t_n (ör. Odlyzko)")
    r.add_argument("--recompute-zeros", action="store_true")
    r.add_argument("--sweep", type=int, default=0, help="hassasiyet taraması örnek sayısı")
    r.add_argument("--out", default="experiments")
    r.add_argument("--site", action="store_true", help="koşudan sonra siteyi üret")
    r.add_argument("--site-out", default="site")
    r.set_defaults(func=_cmd_run)

    s = sub.add_parser("site", help="kayıtlardan statik site üret")
    s.add_argument("--runs", default="experiments")
    s.add_argument("--out", default="site")
    s.set_defaults(func=_cmd_site)

    l = sub.add_parser("lean", help="sıfır verisinden Lean tutarlılık dosyası üret")
    l.add_argument("--zeros", type=int, default=300)
    l.add_argument("--n", type=int, default=30)
    l.add_argument("--out", default="proofs/invariants_check.lean")
    l.set_defaults(func=_cmd_lean)

    sp = sub.add_parser("species", help="tür parametrelerini listele")
    sp.set_defaults(func=_cmd_species)
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return a.func(a)
    except KeyboardInterrupt:  # pragma: no cover
        return 130


if __name__ == "__main__":
    sys.exit(main())
