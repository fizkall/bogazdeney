"""
Sığ su denklemleri için HLL (Harten–Lax–van Leer) yaklaşık Riemann çözücüsü.

Birim genişlik başına korunum değişkenleri U = (h, q = h u) ve akı
F(U) = (q, q u + g h^2 / 2). Tüm fonksiyonlar numpy dizileri üzerinde
vektörel çalışır.
"""
from __future__ import annotations

import numpy as np

G_DEFAULT = 9.81


def physical_flux(h: np.ndarray, u: np.ndarray, g: float = G_DEFAULT):
    """Fiziksel akı vektörü (F_h, F_q)."""
    q = h * u
    return q, q * u + 0.5 * g * h * h


def hll_flux(hL: np.ndarray, uL: np.ndarray, hR: np.ndarray, uR: np.ndarray,
             g: float = G_DEFAULT, h_dry: float = 1e-6):
    """Arayüz başına HLL akısı.

    Dalga hızı tahmini Davis/Einfeldt tipi:
        S_L = min(u_L - c_L, u_R - c_R),  S_R = max(u_L + c_L, u_R + c_R)
    Kuru taraf varsa iki-seyreklenme (two-rarefaction) kuru cephe hızları
    kullanılır: S_L = u_R - 2 c_R (sol kuru), S_R = u_L + 2 c_L (sağ kuru).

    Returns
    -------
    Fh, Fq, smax : kütle akısı, momentum akısı, arayüzdeki maksimum |S|
    """
    cL = np.sqrt(g * np.maximum(hL, 0.0))
    cR = np.sqrt(g * np.maximum(hR, 0.0))
    SL = np.minimum(uL - cL, uR - cR)
    SR = np.maximum(uL + cL, uR + cR)

    dryL = hL <= h_dry
    dryR = hR <= h_dry
    SL = np.where(dryL, uR - 2.0 * cR, SL)
    SR = np.where(dryL, uR + cR, SR)
    SL = np.where(dryR, np.where(dryL, 0.0, uL - cL), SL)
    SR = np.where(dryR, np.where(dryL, 0.0, uL + 2.0 * cL), SR)

    FhL, FqL = physical_flux(hL, uL, g)
    FhR, FqR = physical_flux(hR, uR, g)
    qL, qR = hL * uL, hR * uR

    denom = SR - SL
    safe = np.where(np.abs(denom) < 1e-12, 1.0, denom)
    Fh_star = (SR * FhL - SL * FhR + SL * SR * (hR - hL)) / safe
    Fq_star = (SR * FqL - SL * FqR + SL * SR * (qR - qL)) / safe

    Fh = np.where(SL >= 0.0, FhL, np.where(SR <= 0.0, FhR, Fh_star))
    Fq = np.where(SL >= 0.0, FqL, np.where(SR <= 0.0, FqR, Fq_star))
    both_dry = dryL & dryR
    Fh = np.where(both_dry, 0.0, Fh)
    Fq = np.where(both_dry, 0.0, Fq)
    smax = np.maximum(np.abs(SL), np.abs(SR))
    return Fh, Fq, smax
