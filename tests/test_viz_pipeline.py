"""Koordinat eşleme, harita ve uçtan uca iş akışı testleri (çevrimdışı)."""
import json
import os

import numpy as np
import pytest

from solver import bosphorus_geometry
from solver.bosphorus_data import BOSPHORUS_KNOTS
from viz.geo import AxisMapper


def test_axis_endpoints_match_knots():
    m = AxisMapper()
    lat, lon = m.latlon_at(np.array([0.0, 1.0]))
    assert lat[0] == pytest.approx(BOSPHORUS_KNOTS[0].lat, abs=1e-9)
    assert lon[-1] == pytest.approx(BOSPHORUS_KNOTS[-1].lon, abs=1e-9)


def test_cell_shapes_width_and_bounds():
    geo = bosphorus_geometry(60)
    shapes = AxisMapper().cell_shapes(geo)
    assert len(shapes) == 60
    for s in shapes:
        assert len(s.polygon) == 4
        lat, lon = s.center
        assert 40.95 < lat < 41.26 and 28.95 < lon < 29.16
    # dar kesitte poligon genişliği gerçekten daha dar
    m = AxisMapper()
    def width(s):
        (la1, lo1), _, _, (la2, lo2) = s.polygon
        X1, Y1 = m.to_xy(la1, lo1); X2, Y2 = m.to_xy(la2, lo2)
        return float(np.hypot(X1 - X2, Y1 - Y2))
    w = np.array([width(s) for s in shapes])
    i = int(np.argmin(geo.width_faces[:-1]))
    assert w[i] == pytest.approx(geo.width_faces[i], rel=1e-3)


def test_pipeline_offline_end_to_end(tmp_path):
    pytest.importorskip("folium")
    from pipeline import run_pipeline
    out = run_pipeline(species="palamut", mode="offline", scenario="lodos_ters_akinti",
                       n_cells=80, hours=8, out_dir=str(tmp_path))
    assert out.conditions.source == "offline"
    assert np.mean(out.simulation.final()["u"]) < 0      # orkoz: kuzeye akış
    for k in ("habitat_json", "conditions_json", "map_html", "profile_png"):
        assert os.path.getsize(out.files[k]) > 0
    data = json.loads(open(out.files["habitat_json"], encoding="utf-8").read())
    assert len(data["cells"]) == 80 and data["cells"][0]["lat"] is not None
    html = open(out.files["map_html"], encoding="utf-8").read()
    assert "leaflet" in html.lower() and "İstanbul Boğazı" in html
