# Boğaz Deney — İstanbul Boğazı akıntı & habitat · Riemann zeta sayısal deney katmanı

İki bağımsız sayısal çalışmayı **tek, açık ve yeniden üretilebilir bir deney kaydında**
toplayan açık kaynak araştırma ve görselleştirme projesi:

| Katman | Ne yapar | Veri |
|---|---|---|
| **A · `bosphorus_fluid_habitat`** | İstanbul Boğazı'nın ~31 km'lik ekseninde 1D sığ su denklemleri (HLL Riemann çözücüsü), rüzgâr kaynaklı seviye farkı, balık ve deniz memelisi türleri için enerji maliyeti / sığınak / habitat uygunluğu | Open-Meteo (canlı → kayıtlı önbellek), yoksa **açıkça etiketli** sentetik senaryo |
| **B · `riemann_zeta_experiment`** | Kritik doğru Re(s) = ½ üzerindeki gerçek zeta sıfırları, aralık istatistikleri (GUE ve Poisson karşılaştırması), değişmez kontrolleri, deterministik örnekleme dizisi denemesi | `mpmath.zetazero` ile hesaplanan sıfırlar ya da Odlyzko tablosu |

Her koşu `experiments/run_<run_id>.json` dosyasına yazılır. Sonuçlar tek sayfalık bir
sitede (Harita · Deney & Zeta · Hakkında) gösterilir.

> **Önemli:** İki katman arasında **fiziksel bir ilişki yoktur**. "Akıntı = zeta sıfırı"
> gibi bir iddia yapılmaz. Ortak olan şeyler deney kaydı (`run_id`, zaman damgası) ve yöntemdir:
> gerçek sayısal veri, açık değişmez kontrolleri ve olumsuz sonuçları da yayımlamak.

---

## Riemann problemi ≠ Riemann hipotezi

İkisi de Bernhard Riemann'ın adını taşır ama farklı alanlardır:

- **Riemann problemi** (akışkanlar dinamiği / hiperbolik PDE'ler): Bir süreksizliğin iki
  yanında iki farklı durum varken zamanla ne olacağını sorar. Sonlu hacim çözücüsü her hücre
  sınırında bu problemi **HLL** yöntemiyle yaklaşık olarak çözer. Baraj yıkılması
  (`tests/test_solver.py`, Stoker analitik çözümü) klasik bir Riemann problemidir.
- **Riemann hipotezi** (analitik sayılar teorisi): ζ(s) fonksiyonunun aşikâr olmayan tüm
  sıfırlarının Re(s) = ½ doğrusu üzerinde olduğu sanısı. 1859'dan beri çözülmemiştir.

Bu projedeki hiçbir hesap Riemann hipotezini kanıtlamaz ya da çürütmez. İlk N sıfırın kritik
doğruda olduğunu sayısal olarak doğrulamak, çok daha büyük ölçeklerde uzun zamandır yapılan
bilinen bir kontroldür.

## Bağlam: yapay zekâ, zeta sıfırları ve biçimsel doğrulama

10 Ağustos 2026'da Anthropic bir araştırma notu yayımladı. Nota göre Claude'un yayımlanmamış
bir araştırma sürümü Riemann hipotezini **çözemedi**. Ancak kritik doğru üzerindeki sıfırların
oranı için bilinen alt sınırı %41,6'dan %67,2'ye yükseltti. Çalışmayı Anthropic matematikçileri
**Levent Alpöge** ve **Ralph Furman** inceledi; sonucun Lean ile biçimsel olarak doğrulanmış bir
kanıtı da yayımlandı.

- Not: <https://www.anthropic.com/research/riemann-zeta>
- Lean geliştirmesi: <https://github.com/anthropics/zeta-23-lean>

**Bu proje o çalışmayla ilişkili değildir ve onu yeniden üretmez.** Ondan aldığımız ilham
yöntemle ilgilidir:

1. İddiaları gerçek sayısal veriye bağlamak (köken + hash ile),
2. değişmezleri açıkça ve otomatik olarak kontrol etmek,
3. olumsuz sonuçları da yayımlamak (aşağıdaki örnekleyici sonucuna bakın),
4. doğrulanabilir adımları biçimsel bir dile (Lean 4) taşımaya başlamak (`proofs/`).

## Hızlı başlangıç

```bash
git clone https://github.com/fizkall/bogazdeney && cd bogazdeney
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Deney koşusu: canlı Open-Meteo → kayıtlı önbellek; ikisi de yoksa DURUR
python src/experiment_runner.py --species lufer --site

# Bağlantı yoksa, açıkça etiketli sentetik senaryoyla
python src/experiment_runner.py --allow-synthetic --scenario lodos_ters_akinti --site

# Yalnızca siteyi yeniden üret
python src/viz/site.py        # → site/index.html (tek dosya, tarayıcıda açılır)

pytest -q                     # tüm testler çevrimdışı çalışır
```

| `experiment_runner.py` seçeneği | Açıklama |
|---|---|
| `--species` | `lufer`, `palamut`, `istavrit`, `kefal`, `mirmir`, `mutur`, `afalina` |
| `--mode` | `auto` (canlı → önbellek), `live`, `cache`, `offline` (sentetik) |
| `--allow-synthetic` | Gerçek veri yoksa sentetik senaryoya açıkça izin ver |
| `--zeros N` / `--zeros-file yol` | Zeta sıfır sayısı ya da satır başına bir t_n içeren dosya |
| `--samples N` | Örnekleyici başına hassasiyet taraması örnek sayısı |
| `--site` | Koşudan sonra `site/index.html` dosyasını yeniden üret |

## Veri kökeni politikası

- **Gerçek veri:** Open-Meteo canlı yanıtı. Her başarılı çekim `data/cache/open_meteo_latest.json`
  dosyasına zaman damgasıyla yazılır; sonraki çevrimdışı koşular bu **kayıtlı gerçek** yanıtı
  kullanabilir.
- **Sentetik senaryolar** (`data/scenarios/`): Kuvvetli Poyraz, Lodos Ters Akıntısı ve Sakin
  Sonbahar profilleri ölçüm değildir. Yalnızca test ve gösterim içindir; kayıtta
  `data_is_real: false` olarak, sitede **SENTETİK** rozetiyle görünürler.
- Varsayılan olarak koşucu gerçek veri yoksa **durur**. Sentetik veri ancak
  `--allow-synthetic` ile kullanılır.
- Canlı yanıtta eksik bir alan yalnızca komşu istasyonun *gerçek* değeriyle doldurulur. Hiçbir
  istasyonda gerçek değer yoksa uydurma yapılmaz.
- Zeta sıfırları: kaynak, mpmath sürümü, hassasiyet ve veri özeti (`sha256/16`) kayda yazılır.
  `data/zeta/zeros_mpmath_300.json` dosyası gerçek hesaplanmış ilk 300 sıfırdır.

**Otomatik güncelleme:** `.github/workflows/update-site.yml` her gün GitHub Actions üzerinde
canlı Open-Meteo verisiyle bir deney koşar, siteyi yeniden üretir ve değişiklikleri commit'ler.
Bu iş akışı sentetik veriye izin vermez: gerçek veri alınamazsa o günkü koşu atlanır.

## Proje yapısı

```
src/
  solver/             1D HLL sığ su çözücüsü (geometri, HLL, SSP-RK2, CFL=0.45)
  ecology/            tür profilleri (5 balık + mutur, afalina) ve habitat metrikleri
  adapters/           Open-Meteo istemcisi, rüzgâr→Δη parametrizasyonu, önbellek, senaryolar
  viz/                eksen→koordinat eşleme, site üretici (site.py + site_template.html)
  zeta_module.py      zeta sıfırları, aralıklar, değişmezler, Halton / zeta-Kronecker dizileri
  experiment_runner.py   iki katmanı tek run_id altında çalıştırıp JSON kaydeder
  pipeline.py         (eski) folium haritalı uçtan uca akış
experiments/          run_<run_id>.json kayıtları + schema_example.json
proofs/               bosphorus_zeta_notes.lean, invariants_check.lean (otomatik üretilir)
data/                 scenarios/ (sentetik), zeta/ (gerçek sıfırlar), cache/ (gerçek Open-Meteo)
site/                 yayımlanan statik site (index.html)
tests/                pytest (53 test, ağ gerektirmez)
```

## Deney kaydı (`experiments/run_<run_id>.json`)

`run_id = <UTC zaman damgası>_<yapılandırmanın sha1 özeti>`. Ayrıntılı örnek:
[`experiments/schema_example.json`](experiments/schema_example.json).

```jsonc
{
  "schema_version": "1.0", "run_id": "20261128T144140Z_46cfa1bb", "timestamp": "…",
  "config": { … }, "data_is_real": false, "disclaimer": "…",
  "layers": {
    "bosphorus_fluid_habitat": { "data": {…köken…}, "solver": {…}, "summary": {…},
                                 "checks": [ … ], "sensitivity": { "by_sampler": {…} } },
    "riemann_zeta_experiment": { "zeros": {…}, "spacing": {…}, "checks": [ … ], "sampler": {…} }
  },
  "summary": { "checks_passed": 11, "checks_total": 11, "data_provenance": "…" }
}
```

## Yöntem

### A · Akışkan + habitat
- Değişken genişlikli kanalda kesit ortalamalı 1D sığ su denklemleri; HLL akısı, Audusse (2004)
  hidrostatik yeniden yapılandırması (durgun göl dengesi korunur), SSP-RK2, dinamik CFL = 0.45,
  yarı-örtük Manning sürtünmesi.
- Rüzgâr: eksen bileşeni → τ = ρₐ C_d W|W| → Δη = Δη₀ + K·τ (poyraz artırır, lodos ters akıntı üretebilir).
- Değişmez kontrolleri: durgun göl dengesi, kapalı kanalda kütle korunumu (< 1e-12),
  pozitiflik, sonluluk, kararlı hal.

### B · Zeta
- Açılmış aralıklar: N̄(t) = (t/2π)·log(t/2πe) + 7/8, sₙ = N̄(tₙ₊₁) − N̄(tₙ).
- GUE Wigner varsayımı p(s) = (32/π²)s²e^(−4s²/π) ve Poisson e^(−s) ile KS uzaklığı.
- Kontroller: kesin artan diziler, |ζ(½ + itₙ)| ≈ 0, `mpmath.nzeros(T)` sayımının bulunan sıfır
  sayısına eşitliği (bu aralıktaki tüm sıfırlar kritik doğruda; sonlu bir sayısal doğrulama).

### A × B · Deterministik hassasiyet taraması
Dört belirsiz parametre (Manning n, taban Δη, rüzgâr K, SST sapması) iki farklı dizi ile taranır:
standart **Halton** dizisi ve zeta sıfırlarından türetilen **zeta-Kronecker** dizisi
uₖⱼ = frac(αⱼ·tₖ), αⱼ = √pⱼ / 2π. Tek boyutta {α tₙ} dizisinin mod 1'de düzgün dağıldığı bilinir
(Hlawka); çok boyutlu davranış burada yalnızca deneysel olarak, L2-yıldız sapmasıyla ölçülür.

**Dürüst ilk sonuç:** 16–32 örnek ve 4 boyutta zeta-Kronecker dizisi Halton'dan daha düzgün
değildir; rastgele örneklemeyle benzer düzeydedir. Buna karşın iki dizi de aynı parametre
sıralamasını verir (taban Δη ve Manning n baskındır). Yani zeta dizisi kullanılabilir ama
standart yöntemlerden iyi değildir.

## Biçimsel doğrulama iskeleti (`proofs/`)

- `bosphorus_zeta_notes.lean`: yalnızca çekirdek Lean 4 kullanır. Akı teleskoplaması → kütle
  korunumu, hidrostatik yeniden yapılandırmada pozitiflik ve CFL monotonluğu burada ifade edilir.
- `invariants_check.lean`: kayıttaki ilk 30 sıfırın (⌊tₙ·10⁶⌋) kesin artan olduğunu `decide`
  ile doğrular. Bu bir **veri tutarlılığı** kontrolüdür; sayıların ζ'nin sıfırları olduğunun
  ya da Riemann hipotezinin kanıtı değildir.
- Bu dosyalar geliştirme ortamında Lean kurulamadığı için **henüz derlenmedi**. İlk derlemede küçük
  düzeltmeler gerekebilir: `lean proofs/bosphorus_zeta_notes.lean`.

## Sınırlamalar

- Tek katmanlı model: Boğaz'ın iki katmanlı yapısı (altta Marmara'dan kuzeye akan tuzlu su)
  temsil edilmez. Debi büyüklükleri bu yüzden gerçeğin üzerindedir.
- Batimetri, genişlik ve tür parametreleri yaklaşıktır ve kalibre edilmemiştir.
- Sığınak potansiyeli, yanal anafor 1D'de çözülmediği için vekil göstergelerle tahmin edilir.
- Seyir, balıkçılık yönetimi ya da mühendislik kararları için kullanılmamalıdır.

## Katkı

1. Yeni fiziksel özellik → doğrulama testi; yeni tür → `src/ecology/species.py` (kaynakça notuyla).
2. Testler ağ gerektirmemeli (HTTP için `http_get` enjeksiyonu).
3. Sentetik veri asla gerçek gibi etiketlenmemeli; olumsuz sonuçlar silinmemeli.
4. Kullanıcıya dönük metinler Türkçe, kod adları İngilizce.

## Lisans ve atıf

Kod: [MIT](LICENSE). Hava/deniz verisi: [Open-Meteo](https://open-meteo.com/) (CC BY 4.0).
Altlık haritalar: © Esri, © OpenStreetMap katkıcıları.
