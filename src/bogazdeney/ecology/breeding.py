"""
Üreme takvimi ve basit üreme/yavrulama haritası göstergesi.

Üreme ayları yayımlanmış çalışmalardan alınmıştır (kaynaklar aşağıda, her türde
``source`` alanında). Bu aylar bölgeye göre değişebilir; burada Karadeniz /
Marmara / Kuzey Ege çalışmalarındaki değerler kullanılır.

Harita göstergesi (0–100) iki parçadan oluşan, ÖLÇÜM OLMAYAN basit bir model
göstergesidir:

    üreme_ortamı = 100 · (0.5 · sakin_su + 0.5 · sığınak)
        sakin_su = 1 − enerji_maliyeti / 100   (yumurta/larva/yavru için düşük akıntı)
        sığınak  = sığınak potansiyeli / 100
    üreme_şimdi  = üreme_ortamı · mevsim_katsayısı(ay)
        mevsim_katsayısı = 1 (üreme ayı), 0.5 (komşu ay), 0 (diğer)

Açık deniz yumurtlayan türler (``habitat == "acik_deniz"``) için Boğaz asıl üreme
alanı değildir; gösterge bu türlerde 0.3 ile ölçeklenir ve arayüzde "asıl üreme
alanı Karadeniz/Marmara" diye belirtilir.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Sequence

import numpy as np

AY_ADLARI = ["Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz",
             "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık"]


@dataclass(frozen=True)
class BreedingInfo:
    months: tuple            # 1..12
    peak: tuple              # yoğun aylar
    habitat: str             # "acik_deniz" | "kiyi" | "memeli"
    where: str               # kısa, kullanıcıya dönük açıklama
    kind: str                # "yumurtlama" | "yavrulama"
    source: str
    url: str

    def to_dict(self) -> dict:
        return asdict(self)


BREEDING: Dict[str, BreedingInfo] = {
    "lufer": BreedingInfo(
        (6, 7, 8), (6, 7, 8), "acik_deniz",
        "Karadeniz'de yumurtlar; Boğaz göç yoludur.", "yumurtlama",
        "Kalaycı, Yeşilçiçek & Şahin (2019), Anadolu Çev. ve Hay. Dergisi 4(2):97-103",
        "https://dergipark.org.tr/en/download/article-file/784143"),
    "palamut": BreedingInfo(
        (5, 6, 7, 8), (6, 7), "acik_deniz",
        "Karadeniz ve Marmara'da açık suda yumurtlar.", "yumurtlama",
        "Kahraman, Göktürk, Yıldız & Uzer (2014), Turk J Zool 38(5):614-621",
        "https://journals.tubitak.gov.tr/zoology/vol38/iss5/12"),
    "istavrit": BreedingInfo(
        (4, 5, 6, 7, 8, 9), (7,), "acik_deniz",
        "Marmara ve Karadeniz'de yumurtlar.", "yumurtlama",
        "Torcu Koç & Erdoğan, Bandırma Körfezi T. mediterraneus populasyon parametreleri",
        "https://dergipark.org.tr/tr/download/article-file/683230"),
    "kefal": BreedingInfo(
        (6, 7, 8, 9), (7,), "acik_deniz",
        "Kıyıdan açığa çıkarak yumurtlar.", "yumurtlama",
        "Bekova & Raikova-Petrova (2017), Bulgar Karadeniz kıyısı, J. BioSci. Biotechnol.",
        "https://doi.uni-plovdiv.bg/items/789a567b-91a0-4ca9-89c6-3ab53d99b13c/full"),
    "mirmir": BreedingInfo(
        (5, 6, 7, 8, 9), (6, 7, 8), "kiyi",
        "Kumlu-sığ kıyılarda yumurtlar.", "yumurtlama",
        "Kallianiotis, Torre & Argyri (2005), Sci. Mar. 69(3):391-404",
        "https://scimar.icm.csic.es/index.php/secId/7/IdArt/3160/"),
    "mutur": BreedingInfo(
        (6, 7, 8), (7, 8), "memeli",
        "Yaz aylarında yavrular.", "yavrulama",
        "Gol'din vd. (2015), ICES J. Mar. Sci. 72(3):981 (Azak/Karadeniz karaya vurma ve yavrulama zirvesi)",
        "https://academic.oup.com/icesjms/article/72/3/981/695484"),
    "afalina": BreedingInfo(
        (2, 3, 4, 5, 6, 7, 8, 9, 10), (), "memeli",
        "Üreme dönemi uzundur (en az Şubat–Eylül/Ekim).", "yavrulama",
        "Gol'din & Gladilina (2015), Aquat. Biol. 23:159-166",
        "https://int-res.com/abstracts/ab/v23/n2/p159-166"),
}

OPEN_SEA_SCALE = 0.3


def season_factor(info: BreedingInfo, month: int) -> float:
    if month in info.months:
        return 1.0
    prev_m, next_m = (month - 2) % 12 + 1, month % 12 + 1
    return 0.5 if (prev_m in info.months or next_m in info.months) else 0.0


def months_text(months: Sequence[int]) -> str:
    m = sorted(months)
    if not m:
        return "—"
    if m == list(range(m[0], m[-1] + 1)):
        return AY_ADLARI[m[0] - 1] if len(m) == 1 else f"{AY_ADLARI[m[0] - 1]}–{AY_ADLARI[m[-1] - 1]}"
    return ", ".join(AY_ADLARI[i - 1] for i in m)


def breeding_habitat(energy_cost: np.ndarray, shelter: np.ndarray, info: BreedingInfo) -> np.ndarray:
    calm = 1 - np.asarray(energy_cost, float) / 100.0
    sh = np.asarray(shelter, float) / 100.0
    h = 100.0 * (0.5 * calm + 0.5 * sh)
    if info.habitat == "acik_deniz":
        h = h * OPEN_SEA_SCALE
    return np.clip(h, 0, 100)


def breeding_layer(key: str, energy_cost, shelter, month: int) -> dict:
    info = BREEDING[key]
    hab = breeding_habitat(energy_cost, shelter, info)
    f = season_factor(info, month)
    return {"info": {**info.to_dict(), "months_text": months_text(info.months)},
            "month": month, "season_factor": f,
            "in_season": f >= 1.0,
            "habitat_index": np.round(hab, 1).tolist(),
            "now_index": np.round(hab * f, 1).tolist()}


def living_category(hsi, energy_cost) -> List[str]:
    """Son kullanıcı için 3 sınıf: iyi / orta / zor (HUS yoksa enerji maliyetinden)."""
    out = []
    for h, c in zip(hsi, energy_cost):
        if h is not None and np.isfinite(h):
            out.append("iyi" if h >= 60 else "orta" if h >= 40 else "zor")
        else:
            out.append("iyi" if c <= 40 else "orta" if c <= 70 else "zor")
    return out
