"""
Birleşik deney kaydı: tek ``run_id`` + zaman damgası altında JSON ve CSV.

Çıktı klasörü ``<out>/run_<run_id>/``:

* ``record.json``      – tüm kayıt (iki katman, kontroller, köken bilgisi)
* ``record.csv``       – UZUN (tidy) biçim, her satır: run_id, timestamp, layer,
                         table, row, field, value, status — iki katman tek tabloda
* ``fluid_cells.csv``  – hücre başına akıntı + tür metrikleri
* ``stations.csv``     – istasyon gözlemleri
* ``zeta_zeros.csv``   – n, t_n, ardışık fark, normalleştirilmiş fark
* ``checks.csv``       – tüm değişmez kontrolleri

Eksik değerler CSV'de boş bırakılmaz; ``unavailable`` yazılır.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from datetime import datetime
from typing import Dict, Iterable, List, Optional

import numpy as np

SCHEMA_VERSION = "2.0"
UNAVAILABLE = "unavailable"


def make_run_id(config: dict, when: datetime) -> str:
    h = hashlib.sha1(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()
    return f"{when.strftime('%Y%m%dT%H%M%SZ')}_{h[:8]}"


def _jsonable(o):
    if isinstance(o, np.floating):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def build_record(run_id: str, timestamp: str, config: dict, fluid: dict, zeta: dict,
                 sweep: Optional[dict] = None, package_version: str = "") -> dict:
    checks = list(fluid.get("checks", [])) + list(zeta.get("checks", []))
    rec = {
        "schema_version": SCHEMA_VERSION,
        "package_version": package_version,
        "run_id": run_id,
        "timestamp": timestamp,
        "config": config,
        "disclaimer": ("İki katman arasında fiziksel bir ilişki yoktur; yalnızca aynı deney "
                       "kaydını (run_id, zaman damgası) paylaşırlar. Kayıtta sentetik veya "
                       "rastgele üretilmiş değer yoktur; erişilemeyen veri 'unavailable' "
                       "olarak işaretlenir."),
        "layers": {"bosphorus_fluid_habitat": fluid, "riemann_zeta_experiment": zeta},
        "summary": {
            "fluid_status": fluid.get("status"),
            "zeta_status": zeta.get("status"),
            "data_provenance": fluid.get("data", {}).get("provenance"),
            "checks_passed": sum(bool(c["passed"]) for c in checks),
            "checks_total": len(checks),
        },
    }
    if sweep is not None:
        rec["sensitivity"] = sweep
    return rec


# ------------------------------------------------------------------ CSV
def _val(v):
    if v is None:
        return UNAVAILABLE
    if isinstance(v, float) and not np.isfinite(v):
        return UNAVAILABLE
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return repr(v)
    return v


def _write_csv(path: str, header: List[str], rows: Iterable[List]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for r in rows:
            w.writerow([_val(v) for v in r])


def _long_rows(rec: dict):
    rid, ts = rec["run_id"], rec["timestamp"]
    F = rec["layers"]["bosphorus_fluid_habitat"]
    Z = rec["layers"]["riemann_zeta_experiment"]

    def row(layer, table, r, field, value, status="ok"):
        if value is None:
            status = UNAVAILABLE
        return [rid, ts, layer, table, r, field, value, status]

    L1, L2 = "bosphorus_fluid_habitat", "riemann_zeta_experiment"
    yield row(L1, "layer", 0, "status", F.get("status"), F.get("status"))
    if F.get("reason"):
        yield row(L1, "layer", 0, "reason", F["reason"], F.get("status"))
    data = F.get("data", {})
    yield row(L1, "data", 0, "source_status", data.get("status"), data.get("status"))
    yield row(L1, "data", 0, "retrieved_at", data.get("retrieved_at"))
    for k, st in (data.get("stations") or {}).items():
        for fld, v in st.items():
            if fld != "station_key":
                yield row(L1, "stations", k, fld, v)
    for c in F.get("cells", []):
        for fld, v in c.items():
            if fld != "index":
                yield row(L1, "cells", c["index"], fld, v)
    for c in F.get("checks", []):
        yield row(L1, "checks", c["name"], "passed", c["passed"])
        yield row(L1, "checks", c["name"], "value", c["value"])

    yield row(L2, "layer", 0, "status", Z.get("status"), Z.get("status"))
    if Z.get("reason"):
        yield row(L2, "layer", 0, "reason", Z["reason"], Z.get("status"))
    S = Z.get("series")
    if S:
        for i, n in enumerate(S["n"]):
            yield row(L2, "zeros", n, "t", S["t"][i])
            if i < len(S["gap"]):
                yield row(L2, "zeros", n, "gap_to_next", S["gap"][i])
                yield row(L2, "zeros", n, "normalized_gap_to_next", S["normalized_gap"][i])
    for c in Z.get("checks", []):
        yield row(L2, "checks", c["name"], "passed", c["passed"])
        yield row(L2, "checks", c["name"], "value", c["value"])


def write_outputs(rec: dict, out_dir: str) -> Dict[str, str]:
    """Kaydı JSON + CSV olarak yaz, oluşturulan dosya yollarını döndür."""
    d = os.path.join(out_dir, f"run_{rec['run_id']}")
    os.makedirs(d, exist_ok=True)
    files = {}
    rid, ts = rec["run_id"], rec["timestamp"]

    p = os.path.join(d, "record.json")
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, ensure_ascii=False, indent=1, default=_jsonable)
    files["record_json"] = p

    p = os.path.join(d, "record.csv")
    _write_csv(p, ["run_id", "timestamp", "layer", "table", "row", "field", "value", "status"],
               _long_rows(rec))
    files["record_csv"] = p

    F = rec["layers"]["bosphorus_fluid_habitat"]
    if F.get("cells"):
        cols = list(F["cells"][0])
        p = os.path.join(d, "fluid_cells.csv")
        _write_csv(p, ["run_id", "timestamp"] + cols,
                   ([rid, ts] + [c[k] for k in cols] for c in F["cells"]))
        files["fluid_cells_csv"] = p
    st = (F.get("data") or {}).get("stations") or {}
    if st:
        cols = [k for k in next(iter(st.values())) if k != "station_key"]
        p = os.path.join(d, "stations.csv")
        _write_csv(p, ["run_id", "timestamp", "station"] + cols,
                   ([rid, ts, k] + [v.get(c) for c in cols] for k, v in st.items()))
        files["stations_csv"] = p

    S = rec["layers"]["riemann_zeta_experiment"].get("series")
    if S:
        p = os.path.join(d, "zeta_zeros.csv")
        n = len(S["n"])
        _write_csv(p, ["run_id", "timestamp", "n", "t_n", "gap_to_next", "normalized_gap_to_next"],
                   ([rid, ts, S["n"][i], S["t"][i],
                     S["gap"][i] if i < n - 1 else None,
                     S["normalized_gap"][i] if i < n - 1 else None] for i in range(n)))
        files["zeta_zeros_csv"] = p

    allc = ([("bosphorus_fluid_habitat", c) for c in F.get("checks", [])] +
            [("riemann_zeta_experiment", c)
             for c in rec["layers"]["riemann_zeta_experiment"].get("checks", [])])
    p = os.path.join(d, "checks.csv")
    _write_csv(p, ["run_id", "timestamp", "layer", "name", "passed", "value", "detail"],
               ([rid, ts, l, c["name"], c["passed"], c["value"], c["detail"]] for l, c in allc))
    files["checks_csv"] = p
    return files


def load_records(out_dir: str, limit: int = 10) -> List[dict]:
    """En yeni kayıtlar önce."""
    if not os.path.isdir(out_dir):
        return []
    runs = sorted((d for d in os.listdir(out_dir) if d.startswith("run_")), reverse=True)
    out = []
    for d in runs[:limit]:
        p = os.path.join(out_dir, d, "record.json")
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as fh:
                out.append(json.load(fh))
    return out
