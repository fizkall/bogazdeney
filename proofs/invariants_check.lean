/-!
# Otomatik üretildi: zeta sıfır verisi tutarlılık kontrolü

Kaynak: mpmath · {"method": "mpmath.zetazero(k), k=1..n", "mpmath_version": "1.4.1", "dps": 20, "computed_at": "2026-11-28T14:39:22+00:00", "cache_file": "zeros_mpmath_300.json"}
Veri özeti (sha256/16): 5f0fd6aa2061e877
İlk 30 sıfır, ⌊t_n · 1000000⌋ olarak.

Bu dosya YALNIZCA kayıttaki sayı dizisinin kesin artan olduğunu ve en küçük
ölçekli aralığın 1219290 > 0 olduğunu doğrular. Sayıların gerçekten
ζ(1/2 + i t) = 0 sağladığının ya da Riemann hipotezinin kanıtı DEĞİLDİR.

Yeniden üretmek için: `python -c "import sys; sys.path.insert(0,'src'); import zeta_module as z; z.export_lean_invariants(z.load_zeros(300))"`
-/

namespace BogazDeney.ZetaData

def strictInc : List Nat → Bool
  | a :: b :: t => a < b && strictInc (b :: t)
  | _ => true

def minGap : List Nat → Nat → Nat
  | a :: b :: t, m => minGap (b :: t) (min m (b - a))
  | _, m => m

/-- İlk 30 sıfırın sanal kısımları, ⌊t_n · 1000000⌋. -/
def zerosScaled : List Nat := [
    14134725, 21022039, 25010857, 30424876, 32935061,
    37586178, 40918719, 43327073, 48005150, 49773832,
    52970321, 56446247, 59347044, 60831778, 65112544,
    67079810, 69546401, 72067157, 75704690, 77144840,
    79337375, 82910380, 84735492, 87425274, 88809111,
    92491899, 94651344, 95870634, 98831194, 101317851]

theorem zeros_length : zerosScaled.length = 30 := by decide

theorem zeros_strictly_increasing : strictInc zerosScaled = true := by decide

theorem zeros_min_gap : minGap zerosScaled 6887315 = 1219290 := by decide

end BogazDeney.ZetaData
