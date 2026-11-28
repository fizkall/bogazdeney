"""
Uçtan uca örnek: veri → çözücü → habitat → harita.

Örnekler:
    python examples/run_pipeline.py                         # canlı dene, olmazsa sakin_sonbahar
    python examples/run_pipeline.py --mode offline --scenario lodos_ters_akinti --species palamut
    python examples/run_pipeline.py --all-scenarios --species lufer
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from adapters import list_scenarios  # noqa: E402
from ecology import SPECIES  # noqa: E402
from pipeline import run_pipeline  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Boğaz akıntı + habitat haritası üretici")
    p.add_argument("--species", default="lufer", choices=sorted(SPECIES))
    p.add_argument("--mode", default="auto", choices=["auto", "live", "offline"])
    p.add_argument("--scenario", default="sakin_sonbahar", choices=list_scenarios())
    p.add_argument("--behaviour", default="hold", choices=["hold", "north", "south"],
                   help="hold: yerinde tutunma, north: Karadeniz'e göç, south: Marmara'ya göç")
    p.add_argument("--cells", type=int, default=200)
    p.add_argument("--hours", type=float, default=12.0, help="spin-up süresi")
    p.add_argument("--out", default=os.path.join(HERE, "output"))
    p.add_argument("--all-scenarios", action="store_true")
    a = p.parse_args()

    scenarios = list_scenarios() if a.all_scenarios else [a.scenario]
    mode = "offline" if a.all_scenarios else a.mode
    for sc in scenarios:
        out = run_pipeline(species=a.species, mode=mode, scenario=sc, behaviour=a.behaviour,
                           n_cells=a.cells, hours=a.hours, out_dir=a.out)
        c, f = out.conditions, out.simulation.final()
        s = out.habitats[a.species].summary()
        print(f"\n=== {sc} [{c.source}] ===")
        for n in c.notes:
            print("  not:", n)
        print("  ", c.forcing.explanation)
        print(f"   u: min {f['u'].min():+.2f}  maks {f['u'].max():+.2f} m/s | "
              f"ort. HUS {s['mean_hsi']} | geçilemez hücre {s['impassable_cells']}")
        for k, v in out.files.items():
            print(f"   {k}: {v}")


if __name__ == "__main__":
    main()
