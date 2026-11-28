"""
Parça 1 doğrulaması: Boğaz spin-up simülasyonu + Stoker baraj yıkılması testi.

Çalıştırma:
    python examples/validate_solver.py [--eta-north 0.35] [--hours 12]

Çıktılar: examples/output/solver_validation.png, examples/output/dam_break.png
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bogazdeney.solver import (BoundaryCondition, ShallowWater1D, SolverConfig,
                    run_bosphorus, uniform_channel)


def bosphorus_figure(eta_north: float, eta_south: float, hours: float, out: str) -> None:
    res = run_bosphorus(eta_north=eta_north, eta_south=eta_south,
                        t_end=hours * 3600, n_snapshots=12)
    geo = res.geometry
    xk = geo.x_centers / 1000
    fig, ax = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)

    a = ax[0, 0]
    a.fill_between(xk, geo.bed_cells, -120, color="#c9b48a", label="Taban z_b(x)")
    a.plot(xk, res.eta[-1] * 50, color="#1f77b4", label="η(x) × 50 (görsel abartı)")
    a.set_ylabel("Kot [m]")
    a2 = a.twinx()
    a2.plot(xk, geo.width_cells, color="k", lw=1.5, label="Genişlik B(x)")
    a2.set_ylabel("B [m]")
    a.set_title("Geometri (Karadeniz → Marmara)")
    a.legend(loc="lower left", fontsize=8); a2.legend(loc="lower right", fontsize=8)
    for x0, name in geo.labels[1:-1]:
        if "en dar" in name:
            a.axvline(x0 / 1000, color="r", ls=":", lw=1)
            a.text(x0 / 1000, -115, " Kandilli–Aşiyan", color="r", fontsize=8)

    cmap = plt.cm.viridis(np.linspace(0, 1, len(res.times)))
    for k in range(1, len(res.times)):
        lbl = f"{res.times[k] / 3600:.0f} sa" if k % 3 == 0 or k == len(res.times) - 1 else None
        ax[0, 1].plot(xk, res.u[k], color=cmap[k], label=lbl)
        ax[1, 0].plot(xk, res.h[k], color=cmap[k], label=lbl)
    ax[0, 1].set_title("Kesit ortalamalı akıntı hızı u(x, t)")
    ax[0, 1].set_ylabel("u [m/s]  (+ güneye)")
    ax[1, 0].set_title("Su derinliği h(x, t)")
    ax[1, 0].set_ylabel("h [m]")
    for a in (ax[0, 1], ax[1, 0]):
        a.legend(fontsize=8); a.grid(alpha=0.3); a.set_xlabel("Eksen mesafesi [km]")
    ax[0, 0].set_xlabel("Eksen mesafesi [km]")

    im = ax[1, 1].pcolormesh(xk, res.times / 3600, res.u, shading="auto", cmap="coolwarm",
                             vmin=-res.u.max(), vmax=res.u.max())
    fig.colorbar(im, ax=ax[1, 1], label="u [m/s]")
    ax[1, 1].set_title("Zaman–uzay diyagramı (spin-up)")
    ax[1, 1].set_xlabel("Eksen mesafesi [km]"); ax[1, 1].set_ylabel("t [saat]")
    fig.suptitle(f"1D HLL Sığ Su — Δη = {eta_north - eta_south:+.2f} m, "
                 f"{res.n_steps} adım, dt ∈ [{res.dt_min:.2f}, {res.dt_max:.2f}] s, CFL=0.45")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    f = res.final()
    print(f"[Boğaz] maks u = {f['u'].max():.2f} m/s @ {xk[f['u'].argmax()]:.1f} km, "
          f"ort. Q = {f['Q'].mean():,.0f} m³/s")


def dam_break_figure(out: str) -> None:
    sys.path.insert(0, os.path.join(HERE, "..", "tests"))
    from test_solver import stoker_solution

    geo = uniform_channel(1000.0, 400)
    s = ShallowWater1D(geo, BoundaryCondition("transmissive"),
                       BoundaryCondition("transmissive"), SolverConfig(manning_n=0.0))
    s.set_initial_depth(np.where(geo.x_centers < 500, 10.0, 1.0))
    res = s.run(20.0, n_snapshots=1)
    h_ex, u_ex = stoker_solution(geo.x_centers, 20.0, 500.0, 10.0, 1.0)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    ax[0].plot(geo.x_centers, h_ex, "k-", label="Stoker (analitik)")
    ax[0].plot(geo.x_centers, res.h[-1], "r.", ms=2, label="HLL (N=400)")
    ax[0].set_ylabel("h [m]")
    ax[1].plot(geo.x_centers, u_ex, "k-", label="Stoker (analitik)")
    ax[1].plot(geo.x_centers, res.u[-1], "b.", ms=2, label="HLL (N=400)")
    ax[1].set_ylabel("u [m/s]")
    for a in ax:
        a.set_xlabel("x [m]"); a.legend(); a.grid(alpha=0.3)
    err = np.sum(np.abs(res.h[-1] - h_ex)) / np.sum(h_ex)
    fig.suptitle(f"Baraj yıkılması doğrulaması, t = 20 s — göreli L1 hata = {err:.2%}")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"[Stoker] göreli L1 hata = {err:.3%}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eta-north", type=float, default=0.35)
    p.add_argument("--eta-south", type=float, default=0.0)
    p.add_argument("--hours", type=float, default=12.0)
    args = p.parse_args()
    outdir = os.path.join(HERE, "output")
    os.makedirs(outdir, exist_ok=True)
    bosphorus_figure(args.eta_north, args.eta_south, args.hours,
                     os.path.join(outdir, "solver_validation.png"))
    dam_break_figure(os.path.join(outdir, "dam_break.png"))
    print("Grafikler:", outdir)


if __name__ == "__main__":
    main()
