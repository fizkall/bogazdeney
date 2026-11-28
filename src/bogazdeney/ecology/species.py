"""
Seçilebilir balık/canlı profilleri.

Balık değerleri, türlerin tipik boy aralıkları ve balıklar için genel kurallar
(sürdürülebilir yüzme ≈ 2–4 boy/s, patlama ≈ 8–12 boy/s) ile literatürde
verilen sıcaklık tercihlerinden türetilmiş YAKLAŞIK, İLLÜSTRATİF değerlerdir.
Biyolojik karar desteği için kullanmadan önce saha/literatür verisiyle
kalibre edin. Deniz memelilerinde (mutur, afalina) sıcaklık uygunluğu fizyolojik
sınırdan çok ortam/av tercihini temsil eder; yine illüstratiftir. Yeni tür eklemek için SPECIES sözlüğüne bir SpeciesProfile
eklemek yeterlidir.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict


@dataclass(frozen=True)
class SpeciesProfile:
    key: str
    name_tr: str
    latin: str
    body_length_m: float          # tipik yetişkin boyu
    temp_opt_min: float           # ideal sıcaklık aralığı [°C]
    temp_opt_max: float
    temp_tol_min: float           # tolerans sınırları (uygunluk 0'a iner) [°C]
    temp_tol_max: float
    sustained_speed: float        # sürdürülebilir (aerobik) yüzme hızı [m/s]
    burst_speed: float            # maksimum patlama hızı [m/s]
    cruise_ground_speed: float = 0.3  # göç ederken hedeflenen yere göre hız [m/s]
    group: str = "balik"              # "balik" | "memeli"

    def __post_init__(self) -> None:
        if not (self.temp_tol_min <= self.temp_opt_min <= self.temp_opt_max <= self.temp_tol_max):
            raise ValueError(f"{self.key}: sıcaklık aralıkları tutarsız.")
        if not (0 < self.sustained_speed < self.burst_speed):
            raise ValueError(f"{self.key}: 0 < sürdürülebilir < patlama hızı olmalı.")

    def to_dict(self) -> dict:
        return asdict(self)


SPECIES: Dict[str, SpeciesProfile] = {
    "lufer": SpeciesProfile("lufer", "Lüfer", "Pomatomus saltatrix", 0.35,
                            16, 22, 10, 28, sustained_speed=1.0, burst_speed=4.0),
    "palamut": SpeciesProfile("palamut", "Palamut", "Sarda sarda", 0.45,
                              15, 21, 11, 26, sustained_speed=1.4, burst_speed=5.5,
                              cruise_ground_speed=0.5),
    "istavrit": SpeciesProfile("istavrit", "İstavrit", "Trachurus mediterraneus", 0.18,
                               13, 22, 8, 27, sustained_speed=0.6, burst_speed=2.0),
    "kefal": SpeciesProfile("kefal", "Kefal", "Mugil cephalus", 0.40,
                            15, 25, 6, 32, sustained_speed=0.8, burst_speed=3.0),
    # --- deniz memelileri (Karadeniz alt türleri; Boğaz'da düzenli görülür)
    "mutur": SpeciesProfile("mutur", "Mutur (Karadeniz küçük yunusu)", "Phocoena phocoena relicta",
                            1.5, 8, 20, 4, 27, sustained_speed=1.6, burst_speed=6.0,
                            cruise_ground_speed=1.0, group="memeli"),
    "afalina": SpeciesProfile("afalina", "Afalina (Karadeniz şişe burunlu yunusu)",
                              "Tursiops truncatus ponticus", 2.5, 10, 24, 6, 28,
                              sustained_speed=2.2, burst_speed=8.0,
                              cruise_ground_speed=1.2, group="memeli"),
    "mirmir": SpeciesProfile("mirmir", "Mırmır", "Lithognathus mormyrus", 0.22,
                             16, 24, 10, 29, sustained_speed=0.45, burst_speed=1.6,
                             cruise_ground_speed=0.2),
}

ALIASES = {"lüfer": "lufer", "mırmır": "mirmir", "tırtak": "mutur", "yunus": "afalina"}


def get_species(key: str) -> SpeciesProfile:
    k = key.strip().lower()
    k = ALIASES.get(k, k)
    if k not in SPECIES:
        raise KeyError(f"Bilinmeyen tür {key!r}. Seçenekler: {sorted(SPECIES)}")
    return SPECIES[k]
