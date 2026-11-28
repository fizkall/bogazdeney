"""
Rüzgâr → Boğaz sınır koşulu parametrizasyonu (basit ve açıklanabilir).

Fiziksel gerekçe
----------------
Boğaz'da yüzey akıntısını süren ana etken, Karadeniz ile Marmara arasındaki
su seviyesi farkıdır (tipik Δη ≈ +0.3…0.5 m, Karadeniz yüksek). Rüzgâr bu
farkı iki yoldan değiştirir:

1. Seviye kabarması (setup/setdown): Poyraz (NE) Karadeniz'in güneybatı
   kıyısında suyu yığar ve Marmara'da seviyeyi düşürür → Δη artar, akıntı
   hızlanır. Lodos (SW) tersini yapar → Δη azalır; güçlü ve uzun süreli
   lodosta işaret değiştirerek yüzeyde kuzeye "ters akıntı" (orkoz) oluşur.
2. Doğrudan yüzey sürüklemesi: τ = ρ_a · C_d · W·|W| (eksen bileşeni).

Parametrizasyon:
    W_a   = W · cos(θ_to − φ_eksen)          (+ güneye, Marmara yönüne)
    τ_a   = ρ_a · C_d · W_a · |W_a|           [Pa]
    Δη    = clip(Δη_taban + K · τ_a, −Δη_maks, +Δη_maks)
    η_K   = η_M + Δη

K [m/Pa] etkin bir "yığılma katsayısı"dır (varsayılan 1.0 m/Pa); havza
ölçeği, rüzgâr süresi ve fetch etkilerini tek sayıda toplar ve gözlemle
kalibre edilmesi gereken tek serbest parametredir.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

RHO_AIR = 1.225
DRAG_COEFF = 1.3e-3
#: Boğaz ekseninin Karadeniz → Marmara yönündeki pusula açısı (≈ GGB)
AXIS_BEARING_DEG = 204.0

WIND_ROSE_TR = ["Yıldız (K)", "Poyraz (KD)", "Gündoğusu (D)", "Keşişleme (GD)",
                "Kıble (G)", "Lodos (GB)", "Günbatısı (B)", "Karayel (KB)"]


def wind_name_tr(direction_from_deg: float) -> str:
    """Rüzgârın geldiği yöne göre geleneksel Türkçe adı."""
    return WIND_ROSE_TR[int(((direction_from_deg % 360) + 22.5) // 45) % 8]


def along_axis_component(speed_ms: float, direction_from_deg: float,
                         axis_bearing_deg: float = AXIS_BEARING_DEG) -> float:
    """Rüzgârın Boğaz ekseni boyunca bileşeni [m/s]; + = Marmara'ya (güneye) doğru."""
    toward = (direction_from_deg + 180.0) % 360.0
    return speed_ms * math.cos(math.radians(toward - axis_bearing_deg))


@dataclass
class BoundaryForcing:
    eta_north: float          # Karadeniz sınırı su seviyesi [m]
    eta_south: float          # Marmara sınırı su seviyesi [m]
    delta_eta: float
    wind_along_ms: float
    wind_stress_pa: float     # çözücüye verilecek yüzey gerilmesi (+ güneye)
    wind_name: str
    regime: str
    explanation: str

    def to_dict(self) -> dict:
        return asdict(self)


def wind_to_boundary(wind_speed_ms: float, wind_direction_deg: float,
                     base_delta_eta: float = 0.35, eta_south: float = 0.0,
                     setup_coeff_m_per_pa: float = 1.0, max_delta_eta: float = 0.8,
                     axis_bearing_deg: float = AXIS_BEARING_DEG) -> BoundaryForcing:
    """Rüzgâr hız/yönünü kuzey-güney sınır koşuluna dönüştür."""
    if wind_speed_ms < 0:
        raise ValueError("Rüzgâr hızı negatif olamaz.")
    wa = along_axis_component(wind_speed_ms, wind_direction_deg, axis_bearing_deg)
    tau = RHO_AIR * DRAG_COEFF * wa * abs(wa)
    d_eta = base_delta_eta + setup_coeff_m_per_pa * tau
    d_eta = max(-max_delta_eta, min(max_delta_eta, d_eta))
    name = wind_name_tr(wind_direction_deg)

    if d_eta < 0:
        regime = "ters_akinti"
        desc = "Marmara seviyesi Karadeniz'i aşıyor → yüzeyde kuzeye ters akıntı (orkoz)."
    elif d_eta < 0.5 * base_delta_eta:
        regime = "zayif"
        desc = "Seviye farkı azalmış → güneye akıntı zayıf."
    elif d_eta > 1.3 * base_delta_eta:
        regime = "kuvvetli"
        desc = "Seviye farkı artmış → güneye akıntı kuvvetlenir."
    else:
        regime = "normal"
        desc = "Normal kuzey→güney yüzey akıntısı."
    expl = (f"{name} {wind_speed_ms:.1f} m/s; eksen bileşeni {wa:+.1f} m/s, "
            f"τ = {tau:+.3f} Pa → Δη = {base_delta_eta:+.2f} {setup_coeff_m_per_pa * tau:+.2f} "
            f"= {d_eta:+.2f} m. {desc}")
    return BoundaryForcing(eta_north=eta_south + d_eta, eta_south=eta_south,
                           delta_eta=d_eta, wind_along_ms=wa, wind_stress_pa=tau,
                           wind_name=name, regime=regime, explanation=expl)


def mean_wind(speeds, directions_from):
    """Vektörel ortalama rüzgâr (hız, geldiği yön)."""
    u = v = 0.0
    n = 0
    for s, d in zip(speeds, directions_from):
        if s is None or d is None:
            continue
        u += s * math.sin(math.radians(d))
        v += s * math.cos(math.radians(d))
        n += 1
    if n == 0:
        return 0.0, 0.0
    u /= n; v /= n
    return math.hypot(u, v), (math.degrees(math.atan2(u, v)) + 360.0) % 360.0
