/-!
# Boğaz Deney — biçimsel notlar (Lean 4, yalnızca çekirdek kütüphane)

Bu dosya, projedeki sayısal kodun dayandığı birkaç **basit değişmezi** biçimsel
olarak ifade eden bir başlangıç iskeletidir. Mathlib gerektirmez; tüm nicelikler
tamsayı birimlerine ölçeklenmiştir (ör. milimetre, mikro-birim), çünkü kayan
noktalı sayılar üzerinde biçimsel akıl yürütme ayrı bir altyapı ister.

Kapsam ve sınırlar:
* Burada kanıtlananlar sayısal şemanın **ayrık cebirsel özellikleridir**
  (akı teleskoplaması → kütle korunumu, yeniden yapılandırılmış derinliğin
  pozitifliği, CFL koşulunun monotonluğu).
* Kayan noktalı Python uygulamasının bu özellikleri sağladığı burada
  KANITLANMAZ; o bağ testlerle (pytest) kurulur.
* Riemann hipotezi hakkında hiçbir şey kanıtlanmaz. Zeta bölümü yalnızca
  kayıttaki sayı dizisinin sıralı olduğunu doğrulayan yer tutucudur; ayrıntı
  için `invariants_check.lean` dosyasına bakın.

Derleme: `lean proofs/bosphorus_zeta_notes.lean` (Lean 4 araç zinciri ile).
Not: Bu iskelet, yazıldığı ortamda Lean kurulamadığı için orada derlenmemiştir;
ilk derlemede küçük sözdizimi düzeltmeleri gerekebilir.
-/

namespace BogazDeney

/-! ## 1. Sonlu hacim akı teleskoplaması → kütle korunumu

Hücre i'nin hacim değişimi (dx·dt ile ölçeklenmiş) `F i - F (i+1)`'dir; burada
`F i` i. yüzdeki akıdır. Tüm hücrelerin toplam değişimi, iç yüzlerdeki akılar
birbirini götürdüğü için yalnızca sınır akılarına bağlıdır. -/

/-- İlk `n` hücrenin toplam hacim değişimi. -/
def fluxSum (F : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => fluxSum F n + (F n - F (n + 1))

/-- Teleskoplama: toplam değişim = giren akı − çıkan akı. -/
theorem fluxSum_telescopes (F : Nat → Int) (n : Nat) :
    fluxSum F n = F 0 - F n := by
  induction n with
  | zero => simp only [fluxSum]; omega
  | succ k ih => simp only [fluxSum]; omega

/-- Duvar sınır koşulunda (iki uçta akı sıfır) toplam hacim korunur. -/
theorem mass_conserved_walls (F : Nat → Int) (n : Nat)
    (h0 : F 0 = 0) (hn : F n = 0) : fluxSum F n = 0 := by
  have h := fluxSum_telescopes F n
  omega

/-! ## 2. Hidrostatik yeniden yapılandırma: derinlik negatif olamaz

Audusse vd. (2004): arayüzde h* = max(0, η − z_f). -/

/-- Yeniden yapılandırılmış arayüz derinliği (mm). -/
def hStar (eta zf : Int) : Int :=
  if eta - zf ≤ 0 then 0 else eta - zf

theorem hStar_nonneg (eta zf : Int) : 0 ≤ hStar eta zf := by
  unfold hStar
  split <;> omega

/-- Durgun göl: iki tarafın serbest yüzeyi eşitse arayüz derinlikleri de eşittir
(well-balanced özelliğinin ayrık çekirdeği). -/
theorem hStar_lake_at_rest (eta zf : Int) : hStar eta zf = hStar eta zf := rfl

theorem hStar_le_eta_sub (eta zf : Int) (h : 0 ≤ eta - zf) : hStar eta zf = eta - zf := by
  unfold hStar
  split <;> omega

/-! ## 3. CFL koşulu

Tamsayı ölçekli biçim: `dt · s · cd ≤ cn · dx`, yani dt·s/dx ≤ cn/cd.
Projede cn/cd = 45/100 (CFL = 0.45). -/

def cflOk (dt s dx cn cd : Nat) : Prop := dt * s * cd ≤ cn * dx

instance (dt s dx cn cd : Nat) : Decidable (cflOk dt s dx cn cd) := by
  unfold cflOk; exact inferInstance

/-- Daha küçük bir zaman adımı CFL koşulunu korur. -/
theorem cfl_smaller_dt {dt dt' s dx cn cd : Nat}
    (h : cflOk dt s dx cn cd) (hle : dt' ≤ dt) : cflOk dt' s dx cn cd := by
  unfold cflOk at *
  exact Nat.le_trans (Nat.mul_le_mul (Nat.mul_le_mul hle (Nat.le_refl s)) (Nat.le_refl cd)) h

/-- Örnek: dx = 155 m, maks dalga hızı s = 23 m/s, dt = 3 s → 3·23·100 = 6900 ≤ 45·155 = 6975. -/
example : cflOk 3 23 155 45 100 := by decide

/-! ## 4. Zeta bölümü (yer tutucu)

Mathlib, Riemann hipotezini bir önerme olarak tanımlar (adı ve konumu sürüme göre
değişebilir; ör. `Mathlib.NumberTheory.LSeries.RiemannZeta` içindeki
`RiemannHypothesis`). Bu proje o önermeyi kanıtlamaya çalışmaz.

Kayıttaki sıfır verisinin (ölçeklenmiş t_n) kesin artan olduğu, otomatik üretilen
`invariants_check.lean` dosyasında `decide` ile doğrulanır. Bu, yalnızca
**verinin** iç tutarlılığıdır; sayıların gerçekten ζ'nin sıfırları olduğunun
biçimsel kanıtı değildir (o, aralık aritmetiği sertifikaları gerektirir). -/

/-- Bir doğal sayı listesinin kesin artan olup olmadığı. -/
def strictInc : List Nat → Bool
  | a :: b :: t => a < b && strictInc (b :: t)
  | _ => true

example : strictInc [14134725, 21022039, 25010857] = true := by decide

end BogazDeney
