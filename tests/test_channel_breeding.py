"""Kıyıya oturtulmuş kanal ve üreme/yaşam göstergeleri testleri."""
import numpy as np
import pytest

from bogazdeney.ecology.breeding import (BREEDING, breeding_habitat, breeding_layer,
                                         living_category, months_text, season_factor)
from bogazdeney.solver import bosphorus_geometry
from bogazdeney.solver.channel_fit import fitted_channel, load_coastline
from bogazdeney.viz.geo import AxisMapper


def test_coastline_data_is_packaged():
    c = load_coastline()
    assert c is not None and "OpenStreetMap" in c["source"] and len(c["ways"]) > 50


def test_fitted_channel_matches_real_strait():
    ch = fitted_channel()
    assert 27_000 < ch.length < 32_000                 # Boğaz ~30 km
    w = ch.width[10:-10]
    assert 650 < w.min() < 900                         # en dar kesit ~700–800 m
    assert np.all(ch.width > 0)
    # eksen her istasyonda iki kıyının tam ortasında
    np.testing.assert_allclose(ch.center, (ch.left + ch.right) / 2, atol=1e-6)


def test_narrowest_section_is_near_rumeli_hisari():
    ch = fitted_channel()
    i = 10 + int(np.argmin(ch.width[10:-10]))
    lat, lon = ch.proj.to_latlon(*ch.center[i])
    assert 41.07 < lat < 41.10 and 29.04 < lon < 29.07


def test_geometry_uses_coastline_and_keeps_raw_width():
    g = bosphorus_geometry(100)
    assert g.source == "coastline"
    assert g.width_raw_cells.std() > g.width_cells.std()   # akış genişliği yumuşatılmış
    shapes = AxisMapper().cell_shapes(g)
    assert len(shapes) == 100 and len(shapes[0].polygon) == 4


def test_season_factor_and_text():
    lufer = BREEDING["lufer"]
    assert season_factor(lufer, 7) == 1.0
    assert season_factor(lufer, 5) == 0.5 and season_factor(lufer, 9) == 0.5
    assert season_factor(lufer, 11) == 0.0
    assert months_text((6, 7, 8)) == "Haziran–Ağustos"
    assert season_factor(BREEDING["afalina"], 1) == 0.5     # Şubat'a komşu


def test_every_species_has_sourced_breeding_info():
    from bogazdeney.ecology import SPECIES
    assert set(BREEDING) == set(SPECIES)
    for b in BREEDING.values():
        assert b.months and b.source and b.url.startswith("https://")


def test_open_sea_spawners_are_down_weighted():
    cost, sh = np.array([10.0, 50.0]), np.array([80.0, 0.0])
    open_sea = breeding_habitat(cost, sh, BREEDING["lufer"])
    coastal = breeding_habitat(cost, sh, BREEDING["mirmir"])
    np.testing.assert_allclose(open_sea, coastal * 0.3)
    lay = breeding_layer("lufer", cost, sh, month=11)
    assert lay["in_season"] is False and max(lay["now_index"]) == 0


def test_living_category():
    assert living_category([70, 50, 10], [0, 0, 0]) == ["iyi", "orta", "zor"]
    assert living_category([None, None, None], [20, 60, 90]) == ["iyi", "orta", "zor"]
