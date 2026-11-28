"""Zeta katmanı testleri (paketle gelen gerçek mpmath sıfırları)."""
import numpy as np
import pytest

from bogazdeney import zeta as zm

KNOWN = [14.134725141734693, 21.022039638771555, 25.010857580145688,
         30.424876125859513, 32.935061587739189]


@pytest.fixture(scope="module")
def zs():
    return zm.load_zeros(200)


def test_known_zeros(zs):
    np.testing.assert_allclose(zs.t[:5], KNOWN, atol=1e-9)
    assert zs.n == 200 and zs.source == "mpmath"
    assert zs.provenance.get("cache_file") == "zeros_mpmath_300.json"


def test_mpmath_recompute_matches_cache():
    fresh = zm.compute_zeros_mpmath(5)
    np.testing.assert_allclose(fresh.t, KNOWN, atol=1e-9)


def test_spacing_stats(zs):
    st = zm.spacing_stats(zs.t)
    assert 0.9 < st["normalized_gap"]["mean"] < 1.1
    assert st["ks_distance"]["gue_wigner"] < st["ks_distance"]["poisson"] / 2


def test_invariant_checks_pass(zs):
    checks = zm.invariant_checks(zs, n_residual_samples=4)
    assert all(c.passed for c in checks), [c.to_dict() for c in checks if not c.passed]


def test_checks_detect_bad_data():
    bad = zm.ZeroSet(np.array([14.134725141734693, 21.0, 20.0]), "test")
    names = {c.name: c.passed for c in zm.invariant_checks(bad, 2)}
    assert names["strictly_increasing"] is False and names["zeta_residual"] is False


def test_layer_series_is_consistent():
    layer, zs = zm.zeta_layer(100)
    S = layer["series"]
    assert layer["status"] == "ok"
    assert len(S["t"]) == 100 and len(S["gap"]) == 99
    np.testing.assert_allclose(S["gap"], np.diff(S["t"]))


def test_layer_unavailable_on_bad_file(tmp_path):
    p = tmp_path / "z.txt"; p.write_text("14.13\n")      # tek sıfır: yetersiz
    layer, zs = zm.zeta_layer(10, path=str(p))
    assert layer["status"] == "unavailable" and zs is None and "reason" in layer


def test_zeros_file_loader(tmp_path):
    p = tmp_path / "z.txt"; p.write_text("# yorum\n" + "\n".join(map(str, KNOWN)))
    z = zm.load_zeros_file(str(p))
    assert z.n == 5 and z.source == "file:z.txt"


def test_halton_and_kronecker(zs):
    np.testing.assert_allclose(zm.halton(4, 2)[:, 0], [0.5, 0.25, 0.75, 0.125])
    u = zm.zeta_kronecker(zs.t, 50, 4)
    assert u.shape == (50, 4) and np.all((u >= 0) & (u < 1))
    with pytest.raises(ValueError):
        zm.zeta_kronecker(zs.t, 500, 4)
    rep = zm.sampler_report(zs.t, 16, 4)
    assert set(rep) == {"n", "dim", "halton", "zeta_kronecker", "alphas"}


def test_lean_export(tmp_path, zs):
    p = zm.export_lean_invariants(zs, n=10, path=str(tmp_path / "x.lean"))
    txt = open(p, encoding="utf-8").read()
    assert "14134725, 21022039" in txt and "theorem zeros_strictly_increasing" in txt


def test_package_uses_no_random_generators():
    """Paket kaynak kodunda rastgele sayı üreteci kullanılmamalı."""
    import pathlib
    import bogazdeney
    root = pathlib.Path(bogazdeney.__file__).parent
    for f in root.rglob("*.py"):
        src = f.read_text(encoding="utf-8")
        for bad in ("np.random", "import random", "from random", "default_rng", "Math.random"):
            assert bad not in src, f"{f.name}: {bad}"
    tpl = (root / "viz" / "site_template.html").read_text(encoding="utf-8")
    assert "Math.random" not in tpl
