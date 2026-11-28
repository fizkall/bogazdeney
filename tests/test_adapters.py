"""Adaptör testleri — hepsi çevrimdışı (HTTP katmanı taklit edilir)."""
import json
import math

import numpy as np
import pytest

from adapters import (OpenMeteoClient, OpenMeteoError, along_axis_component,
                      get_conditions, list_scenarios, load_scenario, mean_wind,
                      wind_name_tr, wind_to_boundary)
from adapters.scenarios import ScenarioError


def fake_http(sst=16.0, current_kmh=3.6, wind=8.0, wind_dir=40.0, fail=False):
    calls = []

    def _get(url, timeout):
        calls.append(url)
        if fail:
            raise OpenMeteoError("ağ yok")
        if "marine-api" in url:
            return {"current": {"time": "2026-11-28T15:00", "sea_surface_temperature": sst,
                                "wave_height": 1.1, "wave_direction": 30, "wave_period": 5.0,
                                "ocean_current_velocity": current_kmh,
                                "ocean_current_direction": 200},
                    "current_units": {"ocean_current_velocity": "km/h"}}
        return {"current": {"time": "2026-11-28T15:00", "temperature_2m": 14.0,
                            "wind_speed_10m": wind, "wind_direction_10m": wind_dir},
                "current_units": {"wind_speed_10m": "m/s"}}
    _get.calls = calls
    return _get


# -------------------------------------------------------------- wind physics
def test_wind_names():
    assert wind_name_tr(0).startswith("Yıldız")
    assert wind_name_tr(40).startswith("Poyraz")
    assert wind_name_tr(225).startswith("Lodos")
    assert wind_name_tr(350).startswith("Yıldız")


def test_along_axis_sign():
    assert along_axis_component(10, 24) == pytest.approx(10)      # tam eksenden gelen
    assert along_axis_component(10, 204) == pytest.approx(-10)    # tam tersi
    assert abs(along_axis_component(10, 114)) < 1e-9              # dik


def test_poyraz_strengthens_lodos_reverses():
    calm = wind_to_boundary(0, 0)
    poyraz = wind_to_boundary(14, 35)
    lodos = wind_to_boundary(17, 220)
    assert calm.delta_eta == pytest.approx(0.35)
    assert poyraz.delta_eta > calm.delta_eta and poyraz.regime == "kuvvetli"
    assert lodos.delta_eta < 0 and lodos.regime == "ters_akinti"
    assert lodos.wind_stress_pa < 0 < poyraz.wind_stress_pa
    assert "Lodos" in lodos.explanation


def test_delta_eta_is_capped():
    f = wind_to_boundary(60, 30, max_delta_eta=0.8)
    assert f.delta_eta == pytest.approx(0.8)
    with pytest.raises(ValueError):
        wind_to_boundary(-1, 0)


def test_mean_wind_vector():
    s, d = mean_wind([10, 10], [350, 10])
    assert d == pytest.approx(0, abs=1e-6) or d == pytest.approx(360, abs=1e-6)
    assert s == pytest.approx(10 * math.cos(math.radians(10)))
    assert mean_wind([None], [None]) == (0.0, 0.0)


# -------------------------------------------------------------- scenarios
def test_scenarios_present_and_valid():
    names = list_scenarios()
    assert {"kuvvetli_poyraz", "lodos_ters_akinti", "sakin_sonbahar"} <= set(names)
    for n in names:
        sc = load_scenario(n)
        assert set(sc["stations"]) == {"karadeniz", "orta", "marmara"}


def test_bad_scenario(tmp_path):
    with pytest.raises(ScenarioError):
        load_scenario("yok_boyle_senaryo")
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({"name": "x", "stations": {"a": {}}, "base_delta_eta_m": 0.3}))
    with pytest.raises(ScenarioError):
        load_scenario(str(p))


def test_scenario_regimes():
    assert get_conditions("offline", "kuvvetli_poyraz").forcing.regime == "kuvvetli"
    assert get_conditions("offline", "lodos_ters_akinti").forcing.regime == "ters_akinti"
    assert get_conditions("offline", "sakin_sonbahar").forcing.regime == "normal"


# -------------------------------------------------------------- client
def test_client_parses_and_converts_units():
    http = fake_http(current_kmh=3.6)
    obs = OpenMeteoClient(http_get=http).fetch_all()
    assert set(obs) == {"karadeniz", "orta", "marmara"}
    o = obs["orta"]
    assert o.current_velocity_ms == pytest.approx(1.0)
    assert o.sst_c == 16.0 and o.wind_speed_ms == 8.0
    assert any("current=sea_surface_temperature" in u for u in http.calls)
    assert any("wind_speed_unit=ms" in u for u in http.calls)


def test_client_api_error():
    def bad(url, timeout):
        return {"error": True, "reason": "Invalid coordinate"}
    with pytest.raises(OpenMeteoError):
        OpenMeteoClient(http_get=bad).fetch_marine(41, 29)


# -------------------------------------------------------------- provider
from adapters import NoRealDataError


def test_auto_falls_back_to_synthetic_when_allowed(tmp_path):
    c = get_conditions("auto", "lodos_ters_akinti", cache_path=str(tmp_path / "c.json"),
                       client=OpenMeteoClient(http_get=fake_http(fail=True)))
    assert c.source == "offline-fallback" and not c.is_real
    assert "SENTETİK" in c.provenance
    assert any("Canlı veri alınamadı" in n for n in c.notes)


def test_no_real_data_raises_without_permission(tmp_path):
    with pytest.raises(NoRealDataError):
        get_conditions("auto", allow_synthetic=False, cache_path=str(tmp_path / "c.json"),
                       client=OpenMeteoClient(http_get=fake_http(fail=True)))


def test_live_mode_raises(tmp_path):
    with pytest.raises(OpenMeteoError):
        get_conditions("live", cache_path=str(tmp_path / "c.json"),
                       client=OpenMeteoClient(http_get=fake_http(fail=True)))


def test_live_saves_cache_then_cache_is_used(tmp_path):
    cp = str(tmp_path / "c.json")
    live = get_conditions("live", cache_path=cp, client=OpenMeteoClient(http_get=fake_http(sst=15.5)))
    assert live.source == "live" and live.is_real
    cached = get_conditions("auto", allow_synthetic=False, cache_path=cp,
                            client=OpenMeteoClient(http_get=fake_http(fail=True)))
    assert cached.source == "cache" and cached.is_real
    assert cached.stations["orta"].sst_c == 15.5
    assert cached.retrieved_at == live.retrieved_at


def test_missing_sst_everywhere_is_not_faked(tmp_path):
    c = get_conditions("auto", "sakin_sonbahar", cache_path=str(tmp_path / "c.json"),
                       client=OpenMeteoClient(http_get=fake_http(sst=None)))
    assert c.source == "offline-fallback"   # gerçek SST yok → sahte doldurma yapılmaz


def test_neighbour_fill_uses_real_values(tmp_path):
    base = fake_http(sst=16.0)

    def partial(url, timeout):
        d = base(url, timeout)
        if "marine-api" in url and "41.0780" in url:
            d["current"]["sea_surface_temperature"] = None
        return d
    c = get_conditions("live", cache_path=str(tmp_path / "c.json"),
                       client=OpenMeteoClient(http_get=partial))
    assert c.stations["orta"].sst_c == 16.0
    assert any(f.startswith("sst_c<-") for f in c.stations["orta"].filled_from_fallback)


def test_temperature_profile_interpolates():
    c = get_conditions("offline", "sakin_sonbahar")
    T = c.temperature_profile(np.array([0.0, 0.25, 0.5, 1.0]))
    np.testing.assert_allclose(T, [17.4, 17.6, 17.8, 18.6])
    json.dumps(c.to_dict(), ensure_ascii=False)  # serileştirilebilir
