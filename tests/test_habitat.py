"""Habitat katmanı birim testleri."""
import json

import numpy as np
import pytest

from bogazdeney.ecology import (SPECIES, compute_all_species, compute_habitat, energy_cost_index,
                     get_species, relative_swim_speed, shelter_potential,
                     temperature_suitability)
from bogazdeney.ecology.species import SpeciesProfile


@pytest.fixture
def lufer():
    return get_species("lufer")


def test_species_catalog_and_aliases():
    assert {"lufer", "palamut", "istavrit", "kefal", "mirmir"} <= set(SPECIES)
    assert get_species("Lüfer").key == "lufer"
    with pytest.raises(KeyError):
        get_species("köpekbalığı")


def test_species_validation():
    with pytest.raises(ValueError):
        SpeciesProfile("x", "X", "X x", 0.1, 20, 10, 5, 25, 1.0, 2.0)
    with pytest.raises(ValueError):
        SpeciesProfile("x", "X", "X x", 0.1, 10, 20, 5, 25, 2.0, 1.0)


def test_energy_cost_thresholds(lufer):
    v = np.array([0.0, lufer.sustained_speed, 0.5 * (lufer.sustained_speed + lufer.burst_speed),
                  lufer.burst_speed, 10.0])
    ec = energy_cost_index(v, lufer)
    np.testing.assert_allclose(ec, [0, 60, 80, 100, 100])
    assert np.all(np.diff(ec) >= 0)  # monoton


def test_relative_speed_behaviour(lufer):
    u = np.array([1.0])
    vg = lufer.cruise_ground_speed
    assert relative_swim_speed(u, lufer, "hold")[0] == pytest.approx(1.0)
    assert relative_swim_speed(u, lufer, "north")[0] == pytest.approx(1.0 + vg)
    assert relative_swim_speed(u, lufer, "south")[0] == pytest.approx(1.0 - vg)
    with pytest.raises(ValueError):
        relative_swim_speed(u, lufer, "fly")


def test_temperature_trapezoid(lufer):
    T = np.array([lufer.temp_tol_min - 1, lufer.temp_tol_min, 19, lufer.temp_tol_max, 40])
    s = temperature_suitability(T, lufer)
    np.testing.assert_allclose(s, [0, 0, 1, 0, 0])
    mid = 0.5 * (lufer.temp_tol_min + lufer.temp_opt_min)
    assert temperature_suitability(mid, lufer) == pytest.approx(0.5)


def test_shelter_zero_for_uniform_flow():
    x = np.linspace(0, 10_000, 101)
    out = shelter_potential(x, np.full_like(x, 1.2), np.full_like(x, 1000.0))
    assert np.allclose(out["shelter"], 0.0)


def test_shelter_detects_bay_after_narrows():
    """Dar boğaz (hızlı jet) sonrası genişleyen koyda sığınak potansiyeli yüksek olmalı."""
    x = np.linspace(0, 10_000, 201)
    B = np.where((x > 4000) & (x < 5000), 600.0, 2000.0)
    u = 3000.0 / B  # sabit debi/derinlik: dar kesitte hızlı
    sh = shelter_potential(x, u, B)["shelter"]
    i_jet = np.argmin(np.abs(x - 4500))
    i_bay = np.argmin(np.abs(x - 5600))   # hemen akış-aşağısındaki geniş bölge
    i_far = np.argmin(np.abs(x - 9500))   # uzak, düzgün akış
    assert sh[i_jet] < 5
    assert sh[i_bay] > 50
    assert sh[i_far] < 5


def test_compute_habitat_structure_and_bounds(lufer):
    x = np.linspace(0, 30_000, 60)
    u = 0.5 + 1.5 * np.exp(-((x - 20_000) / 2000) ** 2)
    h = np.full_like(x, 50.0)
    B = 3000 / (1 + 2 * np.exp(-((x - 20_000) / 2000) ** 2))
    T = np.linspace(14, 18, x.size)
    res = compute_habitat(x, u, h, B, T, "lufer")
    assert len(res.cells) == 60
    for name in ("energy_cost", "shelter", "hsi"):
        a = res.array(name)
        assert a.min() >= 0 and a.max() <= 100
    # en hızlı hücrede enerji maliyeti en yüksek
    assert np.argmax(res.array("energy_cost")) == np.argmax(np.abs(u))
    assert res.summary()["impassable_cells"] == 0


def test_hsi_weights_extremes(lufer):
    x = np.linspace(0, 1000, 11); u = np.zeros(11); h = np.ones(11) * 10
    perfect = compute_habitat(x, u, h, 500, 19.0, lufer,
                              weights={"velocity": 1, "temperature": 1, "shelter": 0})
    assert np.allclose(perfect.array("hsi"), 100.0)
    cold = compute_habitat(x, u, h, 500, 0.0, lufer,
                           weights={"velocity": 0, "temperature": 1, "shelter": 0})
    assert np.allclose(cold.array("hsi"), 0.0)


def test_impassable_flag():
    sp = get_species("mirmir")
    x = np.linspace(0, 1000, 5)
    res = compute_habitat(x, np.full(5, sp.burst_speed + 0.1), np.ones(5) * 20, 800, 20, sp)
    assert all(not c.passable for c in res.cells)
    assert np.allclose(res.array("energy_cost"), 100)


def test_json_roundtrip(tmp_path, lufer):
    x = np.linspace(0, 1000, 5)
    res = compute_habitat(x, np.linspace(0, 1, 5), np.ones(5) * 30, 900, 18.0, lufer,
                          lat=np.linspace(41.2, 41.0, 5), lon=np.full(5, 29.05))
    p = tmp_path / "out.json"
    txt = res.to_json(str(p))
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data == json.loads(txt)
    assert data["species"]["key"] == "lufer"
    assert set(data["cells"][0]) >= {"energy_cost", "shelter", "hsi", "lat", "lon"}


def test_all_species():
    x = np.linspace(0, 1000, 5)
    out = compute_all_species(x, np.ones(5), np.ones(5) * 30, 900, 18.0)
    assert set(out) == set(SPECIES)
    # aynı akıntıda yavaş yüzen mırmır, palamuttan daha fazla enerji harcar
    assert out["mirmir"].array("energy_cost").mean() > out["palamut"].array("energy_cost").mean()


def test_missing_temperature_marks_hsi_unavailable(lufer):
    x = np.linspace(0, 1000, 5)
    res = compute_habitat(x, np.linspace(0.2, 1.2, 5), np.ones(5) * 30, 900, None, lufer)
    assert all(c.hsi is None and c.temperature_c is None for c in res.cells)
    assert all(c.energy_cost is not None and c.shelter is not None for c in res.cells)
    s = res.summary()
    assert s["hsi_status"] == "unavailable" and s["mean_hsi"] is None
    json.loads(res.to_json())
