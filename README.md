# bogazdeney

**İstanbul Boğazı akıntı/habitat modeli ve Riemann zeta sayısal deney katmanını
tek deney kaydında yan yana tutan açık kaynak Python paketi.**

`bogazdeney` iki bağımsız **gerçek veri akışını** aynı `run_id` ve zaman damgası altında
tek bir kayda (JSON + CSV) yazar:

| Katman | Girdi (gerçek veri) | Hesap | Çıktı |
|---|---|---|---|
| **A · `bosphorus_fluid_habitat`** | Open-Meteo Weather + Marine API: rüzgâr hızı/yönü, deniz suyu sıcaklığı, dalga, hava sıcaklığı (3 istasyon) · OpenStreetMap kıyı çizgisi | rüzgâr → Karadeniz–Marmara seviye farkı → **1D HLL Riemann çözücüsü** (sığ su denklemleri) → tür bazlı enerji maliyeti, sığınak potansiyeli, habitat uygunluğu, yaşam sınıfı ve üreme göstergesi | hücre başına u, h, debi, SST, 7 tür için metrikler |
| **B · `riemann_zeta_experiment`** | `mpmath.zetazero(n)` ile hesaplanan kritik doğru (Re s = ½) sıfırları | ardışık farklar, ortalama yoğunlukla normalleştirilmiş farklar, GUE/Poisson karşılaştırması, değişmez kontrolleri | n, tₙ, tₙ₊₁ − tₙ, normalleştirilmiş fark |

### İlkeler

- **Sentetik ya da rastgele veri yok.** Paket hiçbir yerde rastgele sayı üreteci
  kullanmaz (bunu bir test denetler) ve hayali hava/deniz senaryosu içermez.
- **Veri yoksa `unavailable`.** Ağ hatası, API hatası ya da eksik alan durumunda değer
  uydurulmaz:
  - Canlı veri ya da kayıtlı gerçek önbellek yoksa akışkan katmanı `status: "unavailable"` olur
    ve nedeni yazılır. Zeta katmanı yine de kaydedilir.
  - Deniz suyu sıcaklığı yoksa akıntı, enerji maliyeti ve sığınak hesaplanır. Sıcaklık
    uygunluğu ve habitat skoru ise `unavailable` olur ve katman `partial` olarak işaretlenir.
  - Yanıtta olmayan tek bir alan `null` kalır, `missing_fields` listesine eklenir ve CSV'de
    `unavailable` yazılır. Komşu istasyondan değer kopyalanmaz.
- **İki katman fiziksel olarak bağlanmaz.** "Akıntı = zeta sıfırı" gibi bir iddia yoktur.
  Katmanlar yalnızca aynı deney kaydını paylaşır. İsteğe bağlı hassasiyet taramasında zeta
  sıfırları yalnızca deterministik bir örnekleme dizisi kaynağı olarak kullanılır ve standart
  Halton dizisiyle kıyaslanır.

---

## Kurulum

```bash
git clone https://github.com/fizkall/bogazdeney && cd bogazdeney
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[test]"
```

Python ≥ 3.9. Bağımlılıklar: `numpy`, `mpmath`. Örnek grafikler için isteğe bağlı olarak
`pip install -e ".[plot]"` (matplotlib).

## Kullanım

```bash
bogazdeney run                     # canlı Open-Meteo → (olmazsa) kayıtlı önbellek → (olmazsa) unavailable
bogazdeney run --mode live         # yalnızca canlı veri
bogazdeney run --mode cache        # yalnızca önceden çekilmiş gerçek yanıt
bogazdeney run --species mutur --zeros 500 --sweep 16 --site
bogazdeney site                    # experiments/ altındaki kayıtlardan site/index.html üret
bogazdeney lean                    # proofs/invariants_check.lean dosyasını sıfır verisinden üret
bogazdeney species                 # tür parametrelerini listele
python -m bogazdeney run …         # aynı CLI
pytest -q                          # 66 test; ağ gerektirmez
```

`run` çıkış kodları: `0` iki katman `ok` ya da `partial`, `3` en az bir katman `unavailable`.
Bu bir hata değil, dürüst bir kayıttır; CI'da ayırt edilebilsin diye ayrı kodla döner.

| `run` seçeneği | Açıklama |
|---|---|
| `--species` | `lufer`, `palamut`, `istavrit`, `kefal`, `mirmir`, `mutur`, `afalina` (tarama için) |
| `--mode` | `auto` (canlı → önbellek), `live`, `cache` |
| `--cache-dir` | Open-Meteo ve hesaplanan zeta sıfırları için önbellek (varsayılan `./.bogazdeney_cache`) |
| `--zeros N` | Kullanılacak sıfır sayısı. İlk 300 sıfır pakette hazır gelir; daha fazlası mpmath ile hesaplanıp önbelleğe yazılır |
| `--zeros-file yol` | Satır başına bir tₙ içeren dosya (ör. Odlyzko'nun tabloları) |
| `--recompute-zeros` | Önbelleği atlayıp sıfırları mpmath ile yeniden hesapla |
| `--sweep N` | Model parametresi hassasiyet taraması (Halton + zeta-Kronecker, deterministik) |
| `--cells`, `--hours` | Çözücü hücre sayısı ve spin-up süresi |

Python'dan:

```python
from bogazdeney.runner import RunConfig, run
rec = run(RunConfig(species="palamut", n_zeros=300), out_dir="experiments")
print(rec["summary"])   # {'fluid_status': 'ok', 'zeta_status': 'ok', 'checks_passed': 12, ...}
```

## Birleşik çıktı

Her koşu `experiments/run_<run_id>/` klasörüne yazılır. `run_id`, UTC zaman damgası ile
yapılandırmanın SHA-1 özetinden oluşur: `20261128T152315Z_382b0dd6`.

| Dosya | İçerik |
|---|---|
| `record.json` | Tüm kayıt: iki katman, veri kökeni, değişmez kontrolleri, isteğe bağlı tarama |
| `record.csv` | **Uzun (tidy) biçim**, iki katman tek tabloda: `run_id, timestamp, layer, table, row, field, value, status` |
| `fluid_cells.csv` | Hücre başına `x_km, lat, lon, width_m, bed_m, depth_m, u_ms, discharge_m3s, sst_c` ve her tür için `*_energy_cost, *_shelter, *_hsi, *_passable` |
| `stations.csv` | İstasyon başına Open-Meteo gözlemleri ve ölçüm zamanı |
| `zeta_zeros.csv` | `n, t_n, gap_to_next, normalized_gap_to_next` |
| `checks.csv` | Tüm değişmez kontrolleri (`passed`, değer, açıklama) |

Her CSV satırı `run_id` ve `timestamp` taşır; tablolar bu iki sütunla birleştirilebilir.
Eksik değerler boş bırakılmaz, `unavailable` yazılır. Kısaltılmış örnek:
[`experiments/schema_example.json`](experiments/schema_example.json).

```jsonc
{
  "schema_version": "2.0", "run_id": "…", "timestamp": "…", "config": {…},
  "layers": {
    "bosphorus_fluid_habitat": {
      "status": "ok | partial | unavailable", "reason": "…",
      "data": { "status": "live | cache | unavailable", "retrieved_at": "…",
                "missing_fields": [], "stations": {…}, "forcing": {…} },
      "cells": [ … ], "summary": {…}, "checks": [ … ] },
    "riemann_zeta_experiment": {
      "status": "ok | unavailable",
      "zeros": { "n": 300, "source": "mpmath", "provenance": {…}, "sha256_16": "…" },
      "series": { "n": […], "t": […], "gap": […], "normalized_gap": […] },
      "spacing": {…}, "checks": [ … ] }
  },
  "summary": { "fluid_status": "…", "zeta_status": "…", "checks_passed": 12, "checks_total": 12 }
}
```

## Yöntem

### A · Akıntı ve habitat

- **Kanal geometrisi (gerçek kıyı):** `src/bogazdeney/data/bosphorus_coastline.json`, OpenStreetMap
  `natural=coastline` verisidir (`scripts/fetch_coastline.py`, © OpenStreetMap katkıcıları, ODbL).
  Eksen boyunca her kesitte eksene dik bir doğru çizilir. Bu doğrunun kıyıyla kesiştiği iki nokta
  bulunur ve eksen bu iki kıyının ortasına oturtulur (`solver/channel_fit.py`). Eksen uzunluğu
  ≈ 29,5 km, en dar kesit ≈ 750 m (Rumeli Hisarı–Anadolu Hisarı).
- **Akış genişliği:** Koylar akışı taşımayan "ölü bölgelerdir". Hücreden hücreye sıçrayan genişlik
  1. derece şemada yapay enerji kaybı üretir. Bu yüzden çözücü ~3 km pencereyle yumuşatılmış
  genişliği kullanır. Gerçek kıyı genişliği (`width_m`) sığınak/koy hesabında kullanılır.
- **Veri:** Open-Meteo `current` uç noktaları, üç istasyonda (Karadeniz girişi, Kandilli–Bebek,
  Marmara çıkışı). Her başarılı çekim zaman damgasıyla önbelleğe yazılır.
- **Sınır koşulu:** Rüzgârın Boğaz ekseni (≈204°) boyunca bileşeni W_a, gerilmesi
  τ = ρₐ C_d W_a|W_a| ve seviye farkı Δη = Δη₀ + K·τ (Δη₀ = 0,35 m, K = 1,0 m/Pa). Poyraz seviye
  farkını artırır, güçlü lodos ters çevirebilir. Δη₀ ve K kalibre edilmesi gereken model
  parametreleridir.
- **Çözücü:** Değişken genişlikli kanalda kesit ortalamalı 1D sığ su denklemleri. Arayüzlerde HLL
  akısı, Audusse (2004) hidrostatik yeniden yapılandırması (durgun su dengesi korunur), SSP-RK2,
  dinamik CFL = 0,45 ve yarı-örtük Manning sürtünmesi. Doğrulama: Stoker baraj yıkılması
  çözümüne göre göreli L1 hata ≈ %0,9 (`examples/validate_solver.py`).
- **Habitat:** Enerji maliyeti, suya göre yüzme hızının türün sürdürülebilir ve patlama hızlarına
  oranından hesaplanır. Sığınak potansiyeli hız kontrastı, yakındaki hız gradyanı ve daralma
  sonrası genişleme gibi vekil göstergelerden gelir. Habitat skoru = 0,45·(1 − maliyet) +
  0,35·sıcaklık uygunluğu + 0,20·sığınak.
- **Son kullanıcı haritaları:** Sitedeki basit görünüm iki haritadan oluşur:
  - **Yaşam:** habitat skoruna göre üç sınıf: iyi (≥ 60), orta (40–60), zor (< 40). SST yoksa
    sınıflar enerji maliyetinden çıkar.
  - **Üreme:** Üreme/yavrulama ayları yayımlanmış çalışmalardan alınır; kaynaklar
    `ecology/breeding.py` dosyasında ve her kayıtta yazılıdır. Haritadaki gösterge
    100·(0,5·sakin su + 0,5·sığınak) × mevsim katsayısıdır (üreme ayı 1, komşu ay 0,5, diğer 0).
    Açık denizde yumurtlayan türlerde (lüfer, palamut, istavrit, kefal) Boğaz asıl üreme alanı
    olmadığı için gösterge 0,3 ile ölçeklenir. Bu basit bir **model göstergesidir**, gözlenmiş
    yumurtlama alanı değildir.
- **Model parametreleri:** Batimetri ve tür eşikleri yayımlanmış kaba
  büyüklüklerden türetilmiş yaklaşık değerlerdir; ölçüm verisi değildir. Kayıtta
  `model_parameters_note` ve `species_parameters` alanlarında açıkça yazılır.

### B · Zeta sıfırları

- `mpmath.zetazero(k)` ile ρₖ = ½ + i tₖ. İlk 300 sıfır (20 basamak hassasiyetle hesaplanıp
  float64 olarak saklanmış) `src/bogazdeney/data/zeros_mpmath_300.json` dosyasında pakete dahildir.
- Normalleştirme: N̄(t) = (t/2π)·log(t/2πe) + 7/8, sₙ = N̄(tₙ₊₁) − N̄(tₙ), ortalama ≈ 1.
- GUE Wigner varsayımı p(s) = (32/π²)s²e^(−4s²/π) ve Poisson e^(−s) ile Kolmogorov–Smirnov uzaklığı.
  İlk 300 sıfırda GUE ≈ 0,06, Poisson ≈ 0,34.
- Kontroller: kesin artan dizi, pozitif farklar, bilinen t₁, örnek sıfırlarda |ζ(½ + itₙ)| < 10⁻⁸,
  `mpmath.nzeros(T)` sayımı = bulunan sıfır sayısı. Son kontrol, bu aralıktaki tüm sıfırların
  kritik doğruda olduğunu sayısal olarak doğrular. Bu sonlu ve uzun zamandır bilinen bir
  kontroldür, Riemann hipotezinin kanıtı **değildir**.

### İsteğe bağlı: deterministik hassasiyet taraması (`--sweep N`)

Gerçek koşullar sabit tutulur. Dört model parametresi (Manning n, Δη₀, K, SST belirsizliği ±2 °C)
iki deterministik diziyle taranır: Halton ve zeta-Kronecker uₖⱼ = frac(αⱼ·tₖ), αⱼ = √pⱼ/2π.
Sonuçlar standartlaştırılmış regresyon katsayılarıdır. **Dürüst ilk bulgu:** 4 boyutta zeta-Kronecker
dizisinin Halton'a karşı tutarlı bir üstünlüğü yoktur. L2-yıldız sapması 12 örnekte biraz daha düşük
(0,0567 / 0,0581), 16 örnekte belirgin şekilde daha yüksek (0,0579 / 0,0453) çıktı. İki dizi de aynı
parametre sıralamasını verir.

## Riemann problemi ≠ Riemann hipotezi

- **Riemann problemi** (hiperbolik kısmi diferansiyel denklemler): bir süreksizliğin iki yanındaki
  durumların zamanla nasıl evrildiğini sorar. A katmanındaki çözücü her hücre sınırında bunu HLL ile
  yaklaşık çözer.
- **Riemann hipotezi** (analitik sayılar teorisi): ζ(s)'nin aşikâr olmayan tüm sıfırlarının
  Re(s) = ½ doğrusunda olduğu sanısı. 1859'dan beri açıktır.

Aynı adı taşımaları dışında aralarında bağ yoktur. Bu paket ikisini aynı kayıtta tutar ama
birinden ötekine sonuç çıkarmaz.

## Bağlam: Riemann, Alpöge, yapay zekâ ve biçimsel doğrulama

10 Ağustos 2026'da Anthropic bir araştırma notu yayımladı. Nota göre Claude'un yayımlanmamış bir
araştırma sürümü Riemann hipotezini **çözemedi**. Ancak kritik doğru üzerindeki sıfırların oranı için
bilinen alt sınırı %41,6'dan %67,2'ye yükseltti. Sonucu Anthropic matematikçileri **Levent Alpöge** ve
**Ralph Furman** inceledi ve Lean'de biçimsel olarak doğrulanabilir bir kanıtı yayımlandı.

- <https://www.anthropic.com/research/riemann-zeta>
- <https://github.com/anthropics/zeta-23-lean>

**Bu paket o çalışmayla ilişkili değildir, onu yeniden üretmez ve Riemann hipotezi hakkında yeni bir
şey söylemez.** O tartışmadan aldığı şey bir çalışma biçimidir:

1. Her iddiayı izlenebilir gerçek veriye bağlamak (köken, zaman damgası, veri özeti),
2. değişmezleri her koşuda otomatik kontrol etmek,
3. alınamayan veriyi `unavailable` diye kaydetmek ve olumsuz sonuçları da yayımlamak,
4. doğrulanabilir küçük adımları biçimsel bir dile taşımaya başlamak (`proofs/`).

## Biçimsel doğrulama iskeleti (`proofs/`)

- `bosphorus_zeta_notes.lean` yalnızca çekirdek Lean 4 kullanır. Akı teleskoplaması → kütle
  korunumu, hidrostatik yeniden yapılandırmada pozitiflik ve CFL monotonluğu burada ifade edilir.
- `invariants_check.lean` (`bogazdeney lean` ile üretilir) ilk 30 sıfırın ⌊tₙ·10⁶⌋ değerlerinin
  kesin artan olduğunu `decide` ile doğrular. Bu bir **veri tutarlılığı** kontrolüdür; sayıların
  ζ'nin sıfırları olduğunun kanıtı değildir.
- Bu dosyalar geliştirme ortamında Lean kurulamadığı için **henüz derlenmedi**. İlk derlemede küçük
  düzeltmeler gerekebilir.

## Site ve otomasyon

- `bogazdeney site`, kayıtlardan tek dosyalık `site/index.html` üretir. Sitede üç sekme vardır:
  Harita (tür ve görünüm seçici), Deney & Zeta ve Hakkında. Site yalnızca kayıttaki değerleri
  gösterir; veri yoksa "VERİ YOK" yazar.
- `.github/workflows/update-site.yml` her gün GitHub Actions üzerinde
  `bogazdeney run --mode live` çalıştırır. Akışkan katmanı gerçek veriyle tamamlanırsa kaydı,
  siteyi ve Lean veri dosyasını commit'ler; `unavailable` ise hiçbir şey commit'lemez.
- `vercel.json`, `site/` klasörünü statik olarak yayımlar.

## Proje yapısı

```
src/bogazdeney/
  cli.py, __main__.py   komut satırı (bogazdeney run | site | lean | species)
  runner.py             iki katmanı tek run_id altında çalıştırır
  record.py             birleşik kayıt; JSON + uzun CSV + tablo CSV'leri
  fluid.py              A katmanı: koşullar → çözücü → habitat, kontroller, tarama
  zeta.py               B katmanı: sıfırlar, farklar, istatistik, kontroller, Lean dışa aktarım
  adapters/             Open-Meteo istemcisi, önbellek, rüzgâr → sınır koşulu
  solver/               1D HLL sığ su çözücüsü ve Boğaz geometrisi
  ecology/              tür profilleri ve habitat metrikleri
  viz/                  eksen → koordinat eşlemesi, statik site
  data/                 zeros_mpmath_300.json (gerçek hesaplanmış sıfırlar),
                        bosphorus_coastline.json (OSM kıyı çizgisi)
scripts/                fetch_coastline.py (OSM Overpass)
tests/                  66 birim testi (ağ yok; HTTP yanıtları test çiftleri)
examples/               validate_solver.py (Stoker karşılaştırması, grafik)
experiments/            run_<run_id>/ kayıtları, schema_example.json
proofs/                 Lean 4 iskeletleri
```

## Sınırlamalar

- Tek katmanlı model: Boğaz'ın iki katmanlı yapısı (altta Marmara'dan kuzeye tuzlu su) yoktur.
  Hesaplanan debi gerçek üst katman debisinin üzerindedir.
- Open-Meteo Marine ızgarası dar Boğaz'ı çözmez. Bazı istasyonlarda SST ya da akıntı `null`
  gelebilir; bu alanlar `unavailable` kalır.
- Geometri ve tür parametreleri kalibre edilmemiştir.
- Seyir, balıkçılık yönetimi ya da mühendislik kararları için kullanılmamalıdır.

## Katkı

1. Testler ağ gerektirmemeli; HTTP için `OpenMeteoClient(http_get=…)` test çifti kullanın.
2. Rastgele sayı üreteci ya da sentetik veri eklemeyin (`tests/test_zeta.py` bunu denetler).
3. Eksik veri için değer üretmek yerine `None`/`unavailable` kaydedin.
4. Yeni tür: `src/bogazdeney/ecology/species.py` (kaynakça notuyla).
5. Kullanıcıya dönük metinler Türkçe, kod adları İngilizce.

## Lisans ve atıf

Kod: [MIT](LICENSE). Hava ve deniz verisi: [Open-Meteo](https://open-meteo.com/) (CC BY 4.0).
Kıyı çizgisi: © [OpenStreetMap](https://www.openstreetmap.org/copyright) katkıcıları (ODbL 1.0).
Altlık haritalar: © Esri, © OpenStreetMap katkıcıları.
