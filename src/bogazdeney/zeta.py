"""
Riemann zeta sayısal deney katmanı (``riemann_zeta_experiment``).

Bu modül İstanbul Boğazı akıntı modeliyle FİZİKSEL OLARAK İLİŞKİLİ DEĞİLDİR.
İki katman yalnızca aynı deney kaydını (``run_id``) paylaşır.

İçerik
------
1. Gerçek sıfır verisi
   * ``mpmath.zetazero(n)`` ile hesaplanan ilk N kritik doğru sıfırı
     ρ_n = 1/2 + i·t_n (sonuç önbelleğe yazılır, köken bilgisiyle), ya da
   * Odlyzko'nun yayımladığı sıfır tabloları (satır başına bir t_n) gibi
     harici bir dosyadan okuma.
2. Aralık istatistikleri
   * ham aralıklar  g_n = t_{n+1} − t_n
   * "açılmış" (unfolded) aralıklar: ortalama yoğunluğa göre normalleştirme
       N̄(t) = (t/2π)·log(t/2πe) + 7/8      (Riemann–von Mangoldt ana terimi)
       s_n = N̄(t_{n+1}) − N̄(t_n),   ortalama ≈ 1
   * GUE Wigner varsayımı p(s) = (32/π²) s² e^{−4s²/π} ve Poisson e^{−s} ile
     karşılaştırma (Montgomery–Odlyzko gözlemi).
3. Değişmez / sınır kontrolleri
   * |ζ(1/2 + i t_n)| ≈ 0 (seçilen sıfırlarda yeniden değerlendirme)
   * t_n kesin artan, aralıklar pozitif
   * ``mpmath.nzeros(T)`` ile kritik şerit sayımı = bulunan sıfır sayısı
     (yani bu aralıktaki tüm sıfırlar kritik doğruda — sonlu, sayısal bir doğrulama;
     Riemann hipotezinin kanıtı DEĞİLDİR)
4. Deterministik örnekleme dizileri (hassasiyet taraması için)
   * Halton dizisi (standart quasi-Monte Carlo referansı)
   * "zeta-Kronecker" dizisi: u_{n,j} = frac(α_j · t_n).
     Tek boyutta {α t_n} dizisinin mod 1 düzgün dağıldığı bilinmektedir
     (Rademacher RH varsayımıyla, Hlawka 1975 koşulsuz). Çok boyutlu
     düzgünlük burada TEORİK OLARAK İDDİA EDİLMEZ; L2-yıldız sapması
     (discrepancy) ile deneysel olarak ölçülür ve Halton ile kıyaslanır.

Modül hiçbir yerde rastgele sayı üreteci kullanmaz.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence

import numpy as np

#: Paketle gelen, önceden hesaplanmış gerçek sıfırlar (salt okunur)
PACKAGE_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
#: Yeni hesaplanan sıfırların yazıldığı kullanıcı önbelleği
ZETA_CACHE_DIR = os.path.join(os.environ.get("BOGAZDENEY_CACHE_DIR",
                                             os.path.join(os.getcwd(), ".bogazdeney_cache")),
                              "zeta")

# Kronecker dizisi için katsayılar: 1/(2π)·√p (p asal) — rasyonel olarak bağımsız
DEFAULT_ALPHAS = tuple(math.sqrt(p) / (2 * math.pi) for p in (2, 3, 5, 7, 11, 13, 17, 19))


# ------------------------------------------------------------------ veri
@dataclass
class ZeroSet:
    t: np.ndarray                      # sıfırların sanal kısımları, artan
    source: str                        # "mpmath" | "file:<yol>"
    provenance: Dict[str, object] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.t.size)

    def sha256(self) -> str:
        return hashlib.sha256(np.asarray(self.t, float).tobytes()).hexdigest()[:16]


def _require_mpmath():
    try:
        import mpmath  # noqa: F401
        return mpmath
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Zeta sıfırlarını hesaplamak için 'mpmath' gerekli: "
                          "pip install mpmath") from exc


def compute_zeros_mpmath(n: int, dps: int = 20) -> ZeroSet:
    """İlk n kritik doğru sıfırını mpmath ile hesapla (yavaş: ~0.07 s/sıfır)."""
    mpmath = _require_mpmath()
    if n < 2:
        raise ValueError("En az 2 sıfır gerekli.")
    old = mpmath.mp.dps
    mpmath.mp.dps = dps
    try:
        t = np.array([float(mpmath.zetazero(k).imag) for k in range(1, n + 1)])
    finally:
        mpmath.mp.dps = old
    return ZeroSet(t, "mpmath", {
        "method": "mpmath.zetazero(k), k=1..n", "mpmath_version": mpmath.__version__,
        "dps": dps, "computed_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})


def load_zeros_file(path: str, max_n: Optional[int] = None) -> ZeroSet:
    """Satır başına bir t_n içeren metin dosyası (ör. Odlyzko 'zeros1')."""
    vals: List[float] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            vals.append(float(line.split()[0]))
            if max_n and len(vals) >= max_n:
                break
    if len(vals) < 2:
        raise ValueError(f"{path}: yeterli sıfır yok.")
    return ZeroSet(np.array(vals), f"file:{os.path.basename(path)}",
                   {"path": os.path.abspath(path)})


def _cache_path(n: int) -> str:
    return os.path.join(ZETA_CACHE_DIR, f"zeros_mpmath_{n}.json")


def save_zero_cache(zs: ZeroSet) -> str:
    os.makedirs(ZETA_CACHE_DIR, exist_ok=True)
    p = _cache_path(zs.n)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump({"source": zs.source, "provenance": zs.provenance, "n": zs.n,
                   "sha256_16": zs.sha256(), "t": [repr(float(x)) for x in zs.t]},
                  fh, ensure_ascii=False, indent=1)
    return p


def _cached_zero_files() -> List[str]:
    out = []
    for d in (PACKAGE_DATA_DIR, ZETA_CACHE_DIR):
        if os.path.isdir(d):
            out += [os.path.join(d, f) for f in sorted(os.listdir(d))
                    if f.startswith("zeros_mpmath_") and f.endswith(".json")]
    return out


def load_zeros(n: int = 300, path: Optional[str] = None, use_cache: bool = True,
               recompute: bool = False) -> ZeroSet:
    """Sıfırları yükle: dosya > önbellek (paket verisi / kullanıcı önbelleği) > mpmath.

    ``recompute=True`` önbelleği atlayıp mpmath ile yeniden hesaplar.
    """
    if path:
        return load_zeros_file(path, n)
    if use_cache and not recompute:
        for fp in _cached_zero_files():
            with open(fp, encoding="utf-8") as fh:
                d = json.load(fh)
            if d.get("n", 0) >= n:
                t = np.array([float(x) for x in d["t"][:n]])
                prov = dict(d.get("provenance", {}), cache_file=os.path.basename(fp))
                return ZeroSet(t, d.get("source", "mpmath"), prov)
    zs = compute_zeros_mpmath(n)
    if use_cache:
        save_zero_cache(zs)
    return zs


# ------------------------------------------------------------- istatistik
def smooth_count(t: np.ndarray) -> np.ndarray:
    """Riemann–von Mangoldt ana terimi N̄(t) = (t/2π)·log(t/2πe) + 7/8."""
    t = np.asarray(t, float)
    return t / (2 * np.pi) * np.log(t / (2 * np.pi * np.e)) + 7.0 / 8.0


def spacing_stats(t: np.ndarray, bins: int = 20, s_max: float = 3.0) -> dict:
    t = np.asarray(t, float)
    gaps = np.diff(t)
    s = np.diff(smooth_count(t))
    edges = np.linspace(0, s_max, bins + 1)
    hist, _ = np.histogram(s, bins=edges, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    gue = 32 / np.pi**2 * centers**2 * np.exp(-4 * centers**2 / np.pi)
    poisson = np.exp(-centers)
    # ampirik CDF ile Kolmogorov–Smirnov uzaklıkları
    ss = np.sort(s)
    ecdf = np.arange(1, ss.size + 1) / ss.size
    gue_cdf = _gue_cdf(ss)
    poi_cdf = 1 - np.exp(-ss)
    return {
        "n_gaps": int(gaps.size),
        "raw_gap": {"min": float(gaps.min()), "max": float(gaps.max()),
                    "mean": float(gaps.mean())},
        "normalized_gap": {"mean": float(s.mean()), "std": float(s.std()),
                           "min": float(s.min()), "max": float(s.max())},
        "ks_distance": {"gue_wigner": float(np.max(np.abs(ecdf - gue_cdf))),
                        "poisson": float(np.max(np.abs(ecdf - poi_cdf)))},
        "histogram": {"bin_centers": centers.round(4).tolist(),
                      "density": hist.round(4).tolist(),
                      "gue_wigner": gue.round(4).tolist(),
                      "poisson": poisson.round(4).tolist()},
    }


def _gue_cdf(s: np.ndarray) -> np.ndarray:
    """Wigner GUE varsayımının sayısal CDF'i."""
    grid = np.linspace(0, max(6.0, float(np.max(s)) + 1), 4001)
    pdf = 32 / np.pi**2 * grid**2 * np.exp(-4 * grid**2 / np.pi)
    cdf = np.concatenate([[0], np.cumsum(0.5 * (pdf[1:] + pdf[:-1]) * np.diff(grid))])
    return np.interp(s, grid, cdf / cdf[-1])


# ------------------------------------------------------------ değişmezler
@dataclass
class Check:
    name: str
    passed: bool
    value: object
    detail: str

    def __post_init__(self) -> None:
        self.passed = bool(self.passed)
        if isinstance(self.value, (np.floating, np.integer, np.bool_)):
            self.value = self.value.item()

    def to_dict(self) -> dict:
        d = asdict(self)
        if isinstance(d["value"], (np.floating, np.integer)):
            d["value"] = d["value"].item()
        return d


def invariant_checks(zs: ZeroSet, n_residual_samples: int = 10,
                     residual_tol: float = 1e-8) -> List[Check]:
    t = zs.t
    out = [
        Check("strictly_increasing", bool(np.all(np.diff(t) > 0)), int(zs.n),
              "t_n kesin artan olmalı"),
        Check("positive_gaps", bool(np.diff(t).min() > 0), float(np.diff(t).min()),
              "en küçük aralık > 0"),
        Check("first_zero", abs(t[0] - 14.134725141734693) < 1e-9, float(t[0]),
              "t_1 ≈ 14.134725141734693 (bilinen değer)"),
    ]
    try:
        mpmath = _require_mpmath()
        idx = np.unique(np.linspace(0, zs.n - 1, min(n_residual_samples, zs.n)).astype(int))
        with mpmath.workdps(25):
            res = [float(abs(mpmath.zeta(mpmath.mpc(0.5, float(t[i]))))) for i in idx]
        out.append(Check("zeta_residual", max(res) < residual_tol, max(res),
                         f"{len(idx)} örnek sıfırda max |ζ(1/2+it_n)| < {residual_tol:g} "
                         "(float64 yuvarlama hatası dahil)"))
        T = float(t[-1] + 0.5 * (t[-1] - t[-2]))
        count = int(mpmath.nzeros(T))
        out.append(Check("strip_count_matches", count == zs.n, count,
                         f"mpmath.nzeros(T={T:.4f}) kritik şeritteki sıfır sayısı = "
                         f"bulunan kritik doğru sıfırı sayısı ({zs.n}); bu aralıkta "
                         "doğru dışında sıfır yok (sonlu sayısal doğrulama)"))
    except ImportError:
        out.append(Check("mpmath_available", False, None,
                         "mpmath yok: kalan sayısal kontroller atlandı"))
    return out


# ------------------------------------------------- deterministik diziler
def _van_der_corput(n: int, base: int) -> np.ndarray:
    out = np.zeros(n)
    for i in range(n):
        k, f, x = i + 1, 1.0 / base, 0.0
        while k > 0:
            x += f * (k % base)
            k //= base
            f /= base
        out[i] = x
    return out


def halton(n: int, dim: int) -> np.ndarray:
    primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29][:dim]
    if len(primes) < dim:
        raise ValueError("En fazla 10 boyut desteklenir.")
    return np.column_stack([_van_der_corput(n, p) for p in primes])


def zeta_kronecker(t: np.ndarray, n: int, dim: int,
                   alphas: Sequence[float] = DEFAULT_ALPHAS, offset: int = 0) -> np.ndarray:
    """u_{k,j} = frac(α_j · t_{k+offset}), k = 0..n−1."""
    if dim > len(alphas):
        raise ValueError(f"En fazla {len(alphas)} boyut.")
    if offset + n > len(t):
        raise ValueError(f"{offset + n} sıfır gerekli, {len(t)} mevcut.")
    tt = np.asarray(t[offset: offset + n], float)[:, None]
    return np.mod(tt * np.asarray(alphas[:dim])[None, :], 1.0)


def l2_star_discrepancy(u: np.ndarray) -> float:
    """Warnock formülüyle L2-yıldız sapması (küçük = daha düzgün)."""
    u = np.asarray(u, float)
    n, d = u.shape
    t1 = 3.0 ** (-d)
    t2 = (2.0 / n) * np.sum(np.prod((1 - u**2) / 2, axis=1))
    mx = np.maximum(u[:, None, :], u[None, :, :])
    t3 = np.sum(np.prod(1 - mx, axis=2)) / n**2
    return float(math.sqrt(max(t1 - t2 + t3, 0.0)))


def scale_samples(u: np.ndarray, bounds: Dict[str, Sequence[float]]) -> List[Dict[str, float]]:
    """[0,1]^d örneklerini adlandırılmış parametre aralıklarına ölçekle."""
    names = list(bounds)
    lo = np.array([bounds[k][0] for k in names]); hi = np.array([bounds[k][1] for k in names])
    x = lo + u[:, : len(names)] * (hi - lo)
    return [dict(zip(names, map(float, row))) for row in x]


def sampler_report(t: np.ndarray, n: int, dim: int) -> dict:
    """Halton ve zeta-Kronecker dizilerinin L2-yıldız sapması (rastgele sayı kullanılmaz)."""
    return {"n": n, "dim": dim,
            "halton": l2_star_discrepancy(halton(n, dim)),
            "zeta_kronecker": l2_star_discrepancy(zeta_kronecker(t, n, dim)),
            "alphas": [float(a) for a in DEFAULT_ALPHAS[:dim]]}


def zeta_layer(n_zeros: int = 300, path: Optional[str] = None,
               sample_n: int = 16, sample_dim: int = 4, recompute: bool = False):
    """Katman çıktısı (sözlük) ve ZeroSet'i döndür.

    Sıfırlar yüklenemez/hesaplanamazsa ``status="unavailable"`` ve neden kaydedilir;
    ZeroSet yerine ``None`` döner. Hiçbir değer uydurulmaz.
    """
    try:
        zs = load_zeros(n_zeros, path, recompute=recompute)
    except (ImportError, OSError, ValueError) as exc:
        return {"layer": "riemann_zeta_experiment", "status": "unavailable",
                "reason": f"{type(exc).__name__}: {exc}"}, None
    t = zs.t
    gaps = np.diff(t)
    norm = np.diff(smooth_count(t))
    layer = {
        "layer": "riemann_zeta_experiment",
        "status": "ok",
        "zeros": {"n": zs.n, "source": zs.source, "provenance": zs.provenance,
                  "sha256_16": zs.sha256(), "t_first": t[:10].round(9).tolist(),
                  "t_last": float(t[-1]),
                  "precision_note": "t_n float64 olarak saklanır (~15-16 anlamlı basamak)"},
        "series": {"n": list(range(1, zs.n + 1)), "t": t.tolist(),
                   "gap": gaps.tolist(), "normalized_gap": norm.tolist()},
        "spacing": spacing_stats(t),
        "checks": [c.to_dict() for c in invariant_checks(zs)],
    }
    if sample_n and sample_n <= zs.n:
        layer["sampler"] = sampler_report(t, sample_n, sample_dim)
    return layer, zs


# ------------------------------------------------------------ Lean dışa aktarım
def export_lean_invariants(zs: ZeroSet, n: int = 30, scale: int = 10**6,
                           path: Optional[str] = None) -> str:
    """İlk n sıfırı ⌊t_n·scale⌋ tamsayıları olarak Lean dosyasına yaz.

    Üretilen dosya kayıttaki verinin kesin artan olduğunu ve en küçük ölçekli
    aralığın pozitif olduğunu ``decide`` ile doğrular. Bu bir VERİ tutarlılık
    kontrolüdür; sayıların ζ'nin sıfırları olduğunun biçimsel kanıtı değildir.
    """
    path = path or os.path.join(os.getcwd(), "proofs", "invariants_check.lean")
    ints = [int(math.floor(float(x) * scale)) for x in zs.t[:n]]
    gaps = [b - a for a, b in zip(ints[:-1], ints[1:])]
    body = ",\n    ".join(", ".join(str(v) for v in ints[i:i + 5]) for i in range(0, len(ints), 5))
    txt = f'''/-!
# Otomatik üretildi: zeta sıfır verisi tutarlılık kontrolü

Kaynak: {zs.source} · {json.dumps(zs.provenance, ensure_ascii=False)}
Veri özeti (sha256/16): {zs.sha256()}
İlk {len(ints)} sıfır, ⌊t_n · {scale}⌋ olarak.

Bu dosya YALNIZCA kayıttaki sayı dizisinin kesin artan olduğunu ve en küçük
ölçekli aralığın {min(gaps)} > 0 olduğunu doğrular. Sayıların gerçekten
ζ(1/2 + i t) = 0 sağladığının ya da Riemann hipotezinin kanıtı DEĞİLDİR.

Yeniden üretmek için: `bogazdeney lean --zeros {zs.n} --n {len(ints)}`
-/

namespace BogazDeney.ZetaData

def strictInc : List Nat → Bool
  | a :: b :: t => a < b && strictInc (b :: t)
  | _ => true

def minGap : List Nat → Nat → Nat
  | a :: b :: t, m => minGap (b :: t) (min m (b - a))
  | _, m => m

/-- İlk {len(ints)} sıfırın sanal kısımları, ⌊t_n · {scale}⌋. -/
def zerosScaled : List Nat := [
    {body}]

theorem zeros_length : zerosScaled.length = {len(ints)} := by decide

theorem zeros_strictly_increasing : strictInc zerosScaled = true := by decide

theorem zeros_min_gap : minGap zerosScaled {max(gaps) + 1} = {min(gaps)} := by decide

end BogazDeney.ZetaData
'''
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(txt)
    return path
