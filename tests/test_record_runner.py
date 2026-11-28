"""Birleşik kayıt, koşucu ve CLI testleri (ağ yok; HTTP test çiftleriyle)."""
import csv
import json
import os
from datetime import datetime, timezone

import numpy as np
import pytest

from bogazdeney.adapters import OpenMeteoClient, OpenMeteoError
from bogazdeney.record import UNAVAILABLE, load_records, make_run_id
from bogazdeney.runner import RunConfig, run
from bogazdeney.viz.geo import AxisMapper
from bogazdeney.solver import bosphorus_geometry


def http(ok=True, sst=16.5):
    def _get(url, timeout):
        if not ok:
            raise OpenMeteoError("ağ yok")
        if "marine-api" in url:
            return {"current": {"time": "2026-11-28T15:00", "sea_surface_temperature": sst,
                                "wave_height": 0.8, "wave_direction": 30, "wave_period": 4.5,
                                "ocean_current_velocity": 2.0, "ocean_current_direction": 200},
                    "current_units": {"ocean_current_velocity": "km/h"}}
        return {"current": {"time": "2026-11-28T15:00", "temperature_2m": 14.0,
                            "wind_speed_10m": 6.0, "wind_direction_10m": 30},
                "current_units": {"wind_speed_10m": "m/s"}}
    return OpenMeteoClient(http_get=_get)


SMALL = dict(n_cells=40, hours=3, n_zeros=120)


def _read_csv(p):
    with open(p, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def test_run_with_live_data_writes_json_and_csv(tmp_path):
    cfg = RunConfig(cache_dir=str(tmp_path / "c"), **SMALL)
    rec = run(cfg, str(tmp_path / "exp"), client=http(), log=lambda *_: None)
    f = rec["_files"]
    assert set(f) >= {"record_json", "record_csv", "fluid_cells_csv", "stations_csv",
                      "zeta_zeros_csv", "checks_csv"}
    data = json.load(open(f["record_json"], encoding="utf-8"))
    assert data["summary"]["fluid_status"] == "ok" and data["summary"]["zeta_status"] == "ok"
    rid, ts = data["run_id"], data["timestamp"]
    # aynı run_id ve zaman damgası tüm CSV'lerde
    for k in ("record_csv", "fluid_cells_csv", "stations_csv", "zeta_zeros_csv", "checks_csv"):
        rows = _read_csv(f[k])
        assert rows and {r["run_id"] for r in rows} == {rid} and {r["timestamp"] for r in rows} == {ts}
    long = _read_csv(f["record_csv"])
    assert {r["layer"] for r in long} == {"bosphorus_fluid_habitat", "riemann_zeta_experiment"}
    cells = _read_csv(f["fluid_cells_csv"])
    assert len(cells) == 40 and "mutur_energy_cost" in cells[0]
    zz = _read_csv(f["zeta_zeros_csv"])
    assert len(zz) == 120 and zz[-1]["gap_to_next"] == UNAVAILABLE


def test_run_without_network_records_unavailable(tmp_path):
    cfg = RunConfig(cache_dir=str(tmp_path / "c"), **SMALL)
    rec = run(cfg, str(tmp_path / "exp"), client=http(ok=False), log=lambda *_: None)
    F = rec["layers"]["bosphorus_fluid_habitat"]
    assert F["status"] == "unavailable" and "cells" not in F
    assert rec["layers"]["riemann_zeta_experiment"]["status"] == "ok"
    assert "fluid_cells_csv" not in rec["_files"]
    long = _read_csv(rec["_files"]["record_csv"])
    st = [r for r in long if r["layer"] == "bosphorus_fluid_habitat" and r["field"] == "status"]
    assert st[0]["value"] == "unavailable" and st[0]["status"] == "unavailable"


def test_cache_then_offline_run_uses_recorded_real_data(tmp_path):
    c = str(tmp_path / "c")
    run(RunConfig(cache_dir=c, **SMALL), str(tmp_path / "e1"), client=http(), log=lambda *_: None)
    rec = run(RunConfig(cache_dir=c, **SMALL), str(tmp_path / "e2"), client=http(ok=False),
              log=lambda *_: None)
    assert rec["layers"]["bosphorus_fluid_habitat"]["data"]["status"] == "cache"
    assert rec["summary"]["fluid_status"] == "ok"


def test_missing_sst_gives_partial_layer(tmp_path):
    rec = run(RunConfig(cache_dir=str(tmp_path / "c"), **SMALL), str(tmp_path / "e"),
              client=http(sst=None), log=lambda *_: None)
    F = rec["layers"]["bosphorus_fluid_habitat"]
    assert F["status"] == "partial" and "hsi" in F["unavailable_metrics"]
    cells = _read_csv(rec["_files"]["fluid_cells_csv"])
    assert cells[0]["lufer_hsi"] == UNAVAILABLE and cells[0]["sst_c"] == UNAVAILABLE
    assert cells[0]["lufer_energy_cost"] != UNAVAILABLE


def test_sweep_is_deterministic(tmp_path):
    cfg = RunConfig(cache_dir=str(tmp_path / "c"), sweep_samples=4, sweep_cells=30,
                    sweep_hours=2, **SMALL)
    a = run(cfg, str(tmp_path / "a"), client=http(), log=lambda *_: None)["sensitivity"]
    b = run(cfg, str(tmp_path / "b"), client=http(), log=lambda *_: None)["sensitivity"]
    assert set(a["by_sampler"]) == {"halton", "zeta_kronecker"}
    assert a["by_sampler"]["halton"]["samples"] == b["by_sampler"]["halton"]["samples"]


def test_run_id_deterministic_for_same_config():
    t = datetime(2026, 1, 1, tzinfo=timezone.utc)
    assert make_run_id({"a": 1}, t) == make_run_id({"a": 1}, t)
    assert make_run_id({"a": 1}, t) != make_run_id({"a": 2}, t)


def test_load_records_newest_first(tmp_path):
    for _ in range(2):
        run(RunConfig(cache_dir=str(tmp_path / "c"), **SMALL), str(tmp_path / "e"),
            client=http(), log=lambda *_: None)
    recs = load_records(str(tmp_path / "e"))
    assert len(recs) >= 1 and recs[0]["run_id"] >= recs[-1]["run_id"]


def test_cli_exit_code_unavailable(tmp_path, monkeypatch):
    from bogazdeney import cli
    from bogazdeney.adapters import open_meteo

    def boom(url, timeout):
        raise OpenMeteoError("ağ yok")
    monkeypatch.setattr(open_meteo, "_default_http_get", boom)
    code = cli.main(["run", "--out", str(tmp_path / "e"), "--cache-dir", str(tmp_path / "c"),
                     "--cells", "30", "--hours", "2", "--zeros", "50"])
    assert code == 3


def test_axis_mapping_bounds():
    shapes = AxisMapper().cell_shapes(bosphorus_geometry(40))
    for s in shapes:
        lat, lon = s.center
        assert 40.95 < lat < 41.26 and 28.95 < lon < 29.16


def test_site_builds_from_records(tmp_path):
    run(RunConfig(cache_dir=str(tmp_path / "c"), **SMALL), str(tmp_path / "e"),
        client=http(), log=lambda *_: None)
    run(RunConfig(cache_dir=str(tmp_path / "c2"), **SMALL), str(tmp_path / "e"),
        client=http(ok=False), log=lambda *_: None)
    from bogazdeney.viz.site import build_site
    p = build_site(runs_dir=str(tmp_path / "e"), out_dir=str(tmp_path / "site"), log=lambda *_: None)
    html = open(p, encoding="utf-8").read()
    assert "Boğaz Deney" in html and "/*__DATA__*/" not in html and "unavailable" in html
