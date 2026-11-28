"""
Biyolojik / habitat uygunluk katmanı.

1D çözücünün çıktısı (u(x), h(x)) ve hücre başına su sıcaklığı üzerinden
tür bazlı üç metrik hesaplar (hepsi 0–100):

1. Enerji Maliyeti İndeksi (EMİ)
   Balığın suya göre yüzmesi gereken hız v_rel, türün eşiklerine oranlanır:
     v_rel ≤ U_s           :  EMİ = 60 · (v_rel / U_s)²     (aerobik bölge, sürükleme ~v²)
     U_s < v_rel < U_b     :  EMİ = 60 + 40 · (v_rel − U_s)/(U_b − U_s)  (anaerobik)
     v_rel ≥ U_b           :  EMİ = 100                      (geçilemez)
   v_rel davranışa bağlıdır: "hold" (yerinde tutunma) → |u|;
   "north" (Karadeniz'e göç) → |u + v_g|; "south" (Marmara'ya göç) → |u − v_g|.

2. Sığınak / Anafor Potansiyeli (SAP)
   1D modelde yanal anafor doğrudan çözülmez; aşağıdaki açıklanabilir
   vekil (proxy) göstergelerle tahmin edilir:
     c = 1 − |u| / max_{pencere}|u|      (komşu jete göre yavaşlık kontrastı)
     g = max_{pencere}|∂u/∂x| / g_ölçek    (yakında güçlü hız gradyanı / kesme)
     e = B / min_{akış-yukarı pencere}B − 1  (daralma sonrası genişleme → akım ayrılması)
     SAP = 100 · clip( √c · (0.6·g + 0.4·e) , 0, 1)
   Düzgün akışta c = 0 → SAP = 0; dar boğaz sonrası geniş koyda SAP yüksek.

3. Genel Habitat Uygunluk Skoru (HUS)
     HUS = 100 · (w_v·(1 − EMİ/100) + w_T·S_T + w_s·SAP/100)
   S_T, türün optimum aralığında 1, tolerans sınırlarına doğru doğrusal
   azalan yamuk (trapezoidal) sıcaklık uygunluğudur.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

from .species import SpeciesProfile, get_species

ArrayLike = Union[float, Sequence[float], np.ndarray]

DEFAULT_WEIGHTS = {"velocity": 0.45, "temperature": 0.35, "shelter": 0.20}


# --------------------------------------------------------------- metrics
def relative_swim_speed(u: np.ndarray, species: SpeciesProfile,
                        behaviour: str = "hold") -> np.ndarray:
    """Balığın suya göre yüzmesi gereken hız [m/s]. u>0 güneye akış."""
    u = np.asarray(u, float)
    vg = species.cruise_ground_speed
    if behaviour == "hold":
        return np.abs(u)
    if behaviour == "north":
        return np.abs(u + vg)
    if behaviour == "south":
        return np.abs(u - vg)
    raise ValueError("behaviour: 'hold' | 'north' | 'south'")


def energy_cost_index(v_rel: np.ndarray, species: SpeciesProfile) -> np.ndarray:
    """Enerji Maliyeti İndeksi (0–100)."""
    v = np.asarray(v_rel, float)
    Us, Ub = species.sustained_speed, species.burst_speed
    aerobic = 60.0 * (v / Us) ** 2
    anaerobic = 60.0 + 40.0 * (v - Us) / (Ub - Us)
    out = np.where(v <= Us, aerobic, np.where(v < Ub, anaerobic, 100.0))
    return np.clip(out, 0.0, 100.0)


def temperature_suitability(T: np.ndarray, species: SpeciesProfile) -> np.ndarray:
    """Yamuk sıcaklık uygunluğu (0–1)."""
    T = np.asarray(T, float)
    s = species
    up = np.clip((T - s.temp_tol_min) / max(s.temp_opt_min - s.temp_tol_min, 1e-9), 0, 1)
    down = np.clip((s.temp_tol_max - T) / max(s.temp_tol_max - s.temp_opt_max, 1e-9), 0, 1)
    return np.minimum(up, down)


def _window_max(a: np.ndarray, radius: int) -> np.ndarray:
    n = a.size
    out = np.empty_like(a)
    for i in range(n):
        out[i] = a[max(0, i - radius): min(n, i + radius + 1)].max()
    return out


def shelter_potential(x: np.ndarray, u: np.ndarray, width: np.ndarray,
                      window_m: float = 2000.0, grad_scale: float = 5e-4
                      ) -> Dict[str, np.ndarray]:
    """Sığınak / Anafor Potansiyeli (0–100) ve bileşenleri.

    Parameters
    ----------
    window_m : komşuluk yarıçapı [m]
    grad_scale : 'güçlü' kabul edilen hız gradyanı [1/s] (5e-4 = 0.5 m/s / km)
    """
    x = np.asarray(x, float); u = np.asarray(u, float); B = np.asarray(width, float)
    speed = np.abs(u)
    dx = float(np.mean(np.diff(x))) if x.size > 1 else 1.0
    r = max(1, int(round(window_m / dx)))

    ref = _window_max(speed, r)
    contrast = np.clip(1.0 - speed / np.maximum(ref, 1e-9), 0.0, 1.0)

    grad = np.abs(np.gradient(u, x)) if x.size > 1 else np.zeros_like(u)
    grad_near = np.clip(_window_max(grad, r) / grad_scale, 0.0, 1.0)

    # Akış-yukarı penceredeki en dar kesite göre genişleme
    expansion = np.zeros_like(B)
    n = B.size
    for i in range(n):
        if u[i] >= 0:   # akış güneye: akış-yukarı = daha küçük indisler
            up = B[max(0, i - r): i + 1]
        else:
            up = B[i: min(n, i + r + 1)]
        expansion[i] = B[i] / up.min() - 1.0
    expansion = np.clip(expansion, 0.0, 1.0)

    sap = 100.0 * np.clip(np.sqrt(contrast) * (0.6 * grad_near + 0.4 * expansion), 0, 1)
    return {"shelter": sap, "contrast": contrast, "gradient": grad_near,
            "expansion": expansion}


# --------------------------------------------------------------- results
@dataclass
class CellHabitat:
    index: int
    x_m: float
    depth_m: float
    velocity_ms: float
    temperature_c: Optional[float]
    relative_swim_speed_ms: float
    energy_cost: float
    shelter: float
    temperature_suitability: Optional[float]
    hsi: Optional[float]
    passable: bool
    lat: Optional[float] = None
    lon: Optional[float] = None


@dataclass
class HabitatResult:
    species: SpeciesProfile
    behaviour: str
    weights: Dict[str, float]
    cells: List[CellHabitat] = field(default_factory=list)

    # dizi erişimi
    def array(self, attr: str) -> np.ndarray:
        """None değerler NaN olur."""
        return np.array([np.nan if getattr(c, attr) is None else getattr(c, attr)
                         for c in self.cells], dtype=float)

    @property
    def hsi_available(self) -> bool:
        return any(c.hsi is not None for c in self.cells)

    def summary(self, top_k: int = 5) -> dict:
        hsi = self.array("hsi"); sh = self.array("shelter"); ec = self.array("energy_cost")
        return {
            "hsi_status": "ok" if self.hsi_available else "unavailable",
            "mean_hsi": round(float(np.nanmean(hsi)), 2) if self.hsi_available else None,
            "mean_energy_cost": round(float(ec.mean()), 2),
            "impassable_cells": int(sum(not c.passable for c in self.cells)),
            "best_cells": ([int(i) for i in np.argsort(-hsi)[:top_k]]
                           if self.hsi_available else []),
            "top_refuges": [int(i) for i in np.argsort(-sh)[:top_k] if sh[i] > 0],
        }

    def to_dict(self) -> dict:
        return {"species": self.species.to_dict(), "behaviour": self.behaviour,
                "weights": self.weights, "summary": self.summary(),
                "cells": [asdict(c) for c in self.cells]}

    def to_json(self, path: Optional[str] = None, indent: int = 2) -> str:
        txt = json.dumps(self.to_dict(), ensure_ascii=False, indent=indent,
                         default=lambda o: float(o) if isinstance(o, np.floating) else str(o))
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(txt)
        return txt


# --------------------------------------------------------------- facade
def compute_habitat(x: ArrayLike, u: ArrayLike, h: ArrayLike, width: ArrayLike,
                    temperature: Optional[ArrayLike], species: Union[str, SpeciesProfile],
                    behaviour: str = "hold",
                    weights: Optional[Dict[str, float]] = None,
                    window_m: float = 2000.0, grad_scale: float = 5e-4,
                    lat: Optional[ArrayLike] = None,
                    lon: Optional[ArrayLike] = None) -> HabitatResult:
    """Tüm hücreler için habitat metriklerini hesapla.

    temperature skaler (tüm kanal), hücre başına dizi ya da None (veri yok) olabilir.
    """
    sp = get_species(species) if isinstance(species, str) else species
    x = np.asarray(x, float); u = np.asarray(u, float); h = np.asarray(h, float)
    B = np.broadcast_to(np.asarray(width, float), x.shape)
    # Sıcaklık verisi yoksa (None) sıcaklık uygunluğu ve HUS "unavailable" olur;
    # enerji maliyeti ve sığınak potansiyeli sıcaklık gerektirmediği için hesaplanır.
    temp_available = temperature is not None
    T = (np.broadcast_to(np.asarray(temperature, float), x.shape) if temp_available
         else np.full(x.shape, np.nan))
    if not (x.shape == u.shape == h.shape):
        raise ValueError("x, u, h aynı boyutta olmalı.")
    w = dict(DEFAULT_WEIGHTS if weights is None else weights)
    tot = sum(w.values())
    if tot <= 0:
        raise ValueError("Ağırlıkların toplamı pozitif olmalı.")
    w = {k: v / tot for k, v in w.items()}

    v_rel = relative_swim_speed(u, sp, behaviour)
    ec = energy_cost_index(v_rel, sp)
    st = temperature_suitability(T, sp)
    sh = shelter_potential(x, u, B, window_m, grad_scale)["shelter"]
    hsi = 100.0 * (w.get("velocity", 0) * (1 - ec / 100.0)
                   + w.get("temperature", 0) * st
                   + w.get("shelter", 0) * sh / 100.0)
    hsi = np.where(h > 0.05, hsi, 0.0)  # kuru hücre
    if not temp_available:
        st = np.full(x.shape, np.nan)
        hsi = np.full(x.shape, np.nan)

    la = None if lat is None else np.asarray(lat, float)
    lo = None if lon is None else np.asarray(lon, float)
    def _r(v, nd):
        return None if not np.isfinite(v) else round(float(v), nd)

    cells = [CellHabitat(
        index=i, x_m=round(float(x[i]), 2), depth_m=round(float(h[i]), 3),
        velocity_ms=round(float(u[i]), 4), temperature_c=_r(T[i], 2),
        relative_swim_speed_ms=round(float(v_rel[i]), 4),
        energy_cost=round(float(ec[i]), 2), shelter=round(float(sh[i]), 2),
        temperature_suitability=_r(st[i], 3), hsi=_r(hsi[i], 2),
        passable=bool(v_rel[i] < sp.burst_speed),
        lat=None if la is None else float(la[i]), lon=None if lo is None else float(lo[i]))
        for i in range(x.size)]
    return HabitatResult(species=sp, behaviour=behaviour, weights=w, cells=cells)


def compute_all_species(x, u, h, width, temperature, behaviour: str = "hold",
                        **kw) -> Dict[str, HabitatResult]:
    from .species import SPECIES
    return {k: compute_habitat(x, u, h, width, temperature, sp, behaviour, **kw)
            for k, sp in SPECIES.items()}
