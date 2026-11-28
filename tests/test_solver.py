"""Çözücü doğrulama testleri: denge, korunum, analitik baraj yıkılması, CFL."""
import numpy as np
import pytest

from bogazdeney.solver import (BoundaryCondition, ShallowWater1D, SolverConfig,
                    bosphorus_geometry, from_functions, hll_flux, run_bosphorus,
                    uniform_channel)


def stoker_solution(x, t, x0, h0, h1, g=9.81):
    """Islak tabanda baraj yıkılması için Stoker analitik çözümü."""
    c0, c1 = np.sqrt(g * h0), np.sqrt(g * h1)

    def f(cm):
        return -8 * c1**2 * cm**2 * (c0 - cm) ** 2 + (cm**2 - c1**2) ** 2 * (cm**2 + c1**2)

    lo, hi = c1, c0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if np.sign(f(mid)) == np.sign(f(lo)):
            lo = mid
        else:
            hi = mid
    cm = 0.5 * (lo + hi)
    hm, um = cm**2 / g, 2 * (c0 - cm)
    S = 2 * cm**2 * (c0 - cm) / (cm**2 - c1**2)
    xi = (x - x0) / t
    h = np.where(xi < -c0, h0,
        np.where(xi < um - cm, (2 * c0 - xi) ** 2 / (9 * g),
        np.where(xi < S, hm, h1)))
    u = np.where(xi < -c0, 0.0,
        np.where(xi < um - cm, 2 / 3 * (xi + c0),
        np.where(xi < S, um, 0.0)))
    return h, u


def test_hll_consistency():
    """Eşit sol/sağ durumda HLL akısı fiziksel akıya eşit olmalı."""
    h = np.array([2.0, 10.0]); u = np.array([0.5, -1.2])
    Fh, Fq, _ = hll_flux(h, u, h, u)
    np.testing.assert_allclose(Fh, h * u)
    np.testing.assert_allclose(Fq, h * u * u + 0.5 * 9.81 * h * h)


def test_lake_at_rest_variable_width_and_bed():
    """Durgun göl: değişken B(x) ve z_b(x) ile hız sıfırda kalmalı (well-balanced)."""
    geo = from_functions(10_000, 100,
                         width_fn=lambda x: 800 + 600 * np.sin(x / 1500.0) ** 2,
                         bed_fn=lambda x: -40 - 30 * np.exp(-((x - 5000) / 1200) ** 2))
    s = ShallowWater1D(geo, BoundaryCondition("wall"), BoundaryCondition("wall"),
                       SolverConfig(manning_n=0.0))
    s.set_initial(eta=0.0)
    s.run(600.0, n_snapshots=1)
    assert np.max(np.abs(s.velocity())) < 1e-10
    assert np.max(np.abs(s.h + geo.bed_cells)) < 1e-10


def test_mass_conservation_closed_channel():
    geo = bosphorus_geometry(120)
    s = ShallowWater1D(geo, BoundaryCondition("wall"), BoundaryCondition("wall"),
                       SolverConfig(manning_n=0.02))
    eta0 = 0.5 * np.exp(-((geo.x_centers - 12_000) / 2000.0) ** 2)
    s.set_initial(eta=eta0)
    v0 = s.total_volume()
    s.run(1800.0, n_snapshots=2)
    assert abs(s.total_volume() - v0) / v0 < 1e-12


def test_dam_break_matches_stoker():
    L, N, t_end = 1000.0, 800, 20.0
    geo = uniform_channel(L, N, width=1.0, bed=0.0)
    s = ShallowWater1D(geo, BoundaryCondition("transmissive"),
                       BoundaryCondition("transmissive"), SolverConfig(manning_n=0.0))
    h_init = np.where(geo.x_centers < 500.0, 10.0, 1.0)
    s.set_initial_depth(h_init)
    res = s.run(t_end, n_snapshots=1)
    h_ex, _ = stoker_solution(geo.x_centers, t_end, 500.0, 10.0, 1.0)
    rel_l1 = np.sum(np.abs(res.h[-1] - h_ex)) / np.sum(h_ex)
    assert rel_l1 < 0.01, rel_l1


def test_dry_bed_positivity():
    geo = uniform_channel(1000.0, 200)
    s = ShallowWater1D(geo, BoundaryCondition("wall"), BoundaryCondition("wall"),
                       SolverConfig(manning_n=0.0))
    s.set_initial_depth(np.where(geo.x_centers < 500.0, 2.0, 0.0))
    s.run(10.0, n_snapshots=1)
    assert np.all(s.h >= 0.0)
    assert np.all(np.isfinite(s.q))


def test_cfl_time_step():
    geo = uniform_channel(1000.0, 100)
    s = ShallowWater1D(geo, BoundaryCondition("wall"), BoundaryCondition("wall"),
                       SolverConfig(cfl=0.45))
    s.set_initial_depth(np.full(100, 9.81), u=1.0)  # c = 9.81 m/s
    assert s.compute_dt() == pytest.approx(0.45 * 10.0 / (1.0 + 9.81))


def test_bosphorus_steady_southward_flow():
    """Karadeniz yüksek → kararlı, güneye akış; dar kesitte hız artmalı."""
    res = run_bosphorus(eta_north=0.35, eta_south=0.0, n_cells=150,
                        t_end=16 * 3600.0, n_snapshots=8)
    f = res.final()
    assert np.all(f["u"] > 0)
    Q = f["Q"]
    # zamanda kararlı hal: son iki anlık görüntü arasında debi değişimi < %0.5
    dQ = np.abs(res.discharge[-1] - res.discharge[-2]).max() / Q.mean()
    assert dQ < 5e-3
    # uzayda yaklaşık sabit debi (1. derece şemanın sayısal difüzyonu payı ile)
    assert (Q.max() - Q.min()) / Q.mean() < 0.06
    geo = res.geometry
    i_narrow = int(np.argmin(geo.width_cells * f["h"]))
    assert f["u"][i_narrow] == pytest.approx(f["u"].max(), rel=0.05)


def test_wind_stress_slows_flow():
    """Ters yönlü (kuzeye) rüzgâr gerilmesi güneye akışı yavaşlatmalı."""
    kw = dict(eta_north=0.1, eta_south=0.0, n_cells=100, t_end=8 * 3600.0, n_snapshots=2)
    calm = run_bosphorus(**kw).final()["u"].mean()
    lodos = run_bosphorus(wind_stress=-0.4, **kw).final()["u"].mean()
    assert lodos < calm


def test_reversed_level_gives_northward_flow():
    """Marmara seviyesi Karadeniz'den yüksekse (orkoz/ters akıntı) akış kuzeye döner."""
    res = run_bosphorus(eta_north=0.0, eta_south=0.2, n_cells=100,
                        t_end=8 * 3600.0, n_snapshots=2)
    assert np.all(res.final()["u"] < 0)


def test_invalid_bc():
    with pytest.raises(ValueError):
        BoundaryCondition("level")
    with pytest.raises(ValueError):
        BoundaryCondition("magic", 1.0)
