"""Zeta modülü ve deney koşucusu testleri (çevrimdışı; önbellekteki gerçek sıfırlar)."""
import json
import os

import numpy as np
import pytest

import zeta_module as zm

KNOWN = [14.134725141734693, 21.022039638771555, 25.010857580145688,
         30.424876125859513, 32.935061587739189]


@pytest.fixture(scope="module")
def zs():
    return zm.load_zeros(200)


def test_known_zeros(zs):
    np.testing.assert_allclose(zs.t[:5], KNOWN, atol=1e-9)
    assert zs.n == 200 and zs.source == "mpmath"


def test_spacing_stats_mean_near_one(zs):
    st = zm.spacing_stats(zs.t)
    assert 0.9 < st["normalized_gap"]["mean"] < 1.1
    # GUE, Poisson'dan belirgin şekilde daha iyi uymalı (Montgomery–Odlyzko)
    assert st["ks_distance"]["gue_wigner"] < st["ks_distance"]["poisson"] / 2


def test_invariant_checks_pass(zs):
    checks = zm.invariant_checks(zs, n_residual_samples=4)
    assert all(c.passed for c in checks), [c.to_dict() for c in checks if not c.passed]
    assert {c.name for c in checks} >= {"strictly_increasing", "zeta_residual",
                                         "strip_count_matches"}


def test_checks_detect_bad_data():
    bad = zm.ZeroSet(np.array([14.134725141734693, 21.0, 20.0]), "test")
    names = {c.name: c.passed for c in zm.invariant_checks(bad, 2)}
    assert names["strictly_increasing"] is False
    assert names["zeta_residual"] is False


def test_halton_first_points():
    h = zm.halton(4, 2)
    np.testing.assert_allclose(h[:, 0], [0.5, 0.25, 0.75, 0.125])
    np.testing.assert_allclose(h[:, 1], [1 / 3, 2 / 3, 1 / 9, 4 / 9])


def test_zeta_kronecker_in_unit_cube(zs):
    u = zm.zeta_kronecker(zs.t, 50, 4)
    assert u.shape == (50, 4) and np.all((u >= 0) & (u < 1))
    with pytest.raises(ValueError):
        zm.zeta_kronecker(zs.t, 500, 4)


def test_discrepancy_ordering():
    rng = np.random.default_rng(1)
    assert zm.l2_star_discrepancy(zm.halton(128, 2)) < zm.l2_star_discrepancy(rng.random((128, 2)))


def test_scale_samples():
    s = zm.scale_samples(np.array([[0.0, 1.0], [0.5, 0.5]]), {"a": [1, 3], "b": [10, 20]})
    assert s == [{"a": 1.0, "b": 20.0}, {"a": 2.0, "b": 15.0}]


def test_lean_export(tmp_path, zs):
    p = zm.export_lean_invariants(zs, n=10, path=str(tmp_path / "x.lean"))
    txt = open(p, encoding="utf-8").read()
    assert "14134725, 21022039" in txt and "theorem zeros_strictly_increasing" in txt


def test_run_experiment_offline(tmp_path):
    from adapters import NoRealDataError  # noqa: F401
    from experiment_runner import RunConfig, run_experiment
    cfg = RunConfig(mode="offline", scenario="kuvvetli_poyraz", allow_synthetic=True,
                    n_cells=50, hours=4, n_zeros=200, sweep_samples=4, sweep_cells=40,
                    sweep_hours=3)
    rec = run_experiment(cfg, str(tmp_path), log=lambda *a: None)
    data = json.loads(open(rec["_path"], encoding="utf-8").read())
    assert data["run_id"] in os.path.basename(rec["_path"])
    assert data["data_is_real"] is False
    assert set(data["layers"]) == {"bosphorus_fluid_habitat", "riemann_zeta_experiment"}
    sens = data["layers"]["bosphorus_fluid_habitat"]["sensitivity"]
    assert set(sens["by_sampler"]) == {"halton", "zeta_kronecker"}
    assert data["summary"]["checks_total"] >= 10


def test_run_id_deterministic_for_same_config():
    from datetime import datetime, timezone
    from experiment_runner import RunConfig, make_run_id
    t = datetime(2026, 1, 1, tzinfo=timezone.utc)
    assert make_run_id(RunConfig(), t) == make_run_id(RunConfig(), t)
    assert make_run_id(RunConfig(), t) != make_run_id(RunConfig(species="kefal"), t)
