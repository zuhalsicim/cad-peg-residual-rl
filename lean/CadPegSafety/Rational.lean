/-
# Constructive Exact Rational Arithmetic (`QRat`)

Zero-dependency constructive rational arithmetic, division Galois connections,
and 1-Lipschitz interval clamping for tight-clearance contact-safety proofs
in Lean 4.36.0. Every definition and theorem avoids `Classical.choice` and `sorryAx`.
-/

namespace CadPegSafety

/-- Exact rational number `num / den` with strictly positive natural denominator. -/
structure QRat where
  num : Int
  den : Nat
  den_pos : 0 < den
  deriving DecidableEq, Repr

/-- Construct an exact rational `n / d` from a decidable positive denominator. -/
def qmk (n : Int) (d : Nat) (hd : 0 < d := by decide) : QRat :=
  ⟨n, d, hd⟩

namespace QRat

theorem den_int_pos (q : QRat) : (0 : Int) < (q.den : Int) :=
  Int.ofNat_lt.mpr q.den_pos

theorem den_int_nonneg (q : QRat) : (0 : Int) ≤ (q.den : Int) :=
  Int.le_of_lt (den_int_pos q)

def zero : QRat := ⟨0, 1, Nat.zero_lt_one⟩
def one : QRat := ⟨1, 1, Nat.zero_lt_one⟩
def two : QRat := ⟨2, 1, Nat.zero_lt_one⟩

def ofInt (n : Int) : QRat := ⟨n, 1, Nat.zero_lt_one⟩

instance : Inhabited QRat := ⟨zero⟩

/-- Rational equivalence via cross-multiplication. -/
def Eqv (a b : QRat) : Prop :=
  a.num * (b.den : Int) = b.num * (a.den : Int)

/-- Rational ordering `a <= b` via cross-multiplication. -/
def le (a b : QRat) : Prop :=
  a.num * (b.den : Int) ≤ b.num * (a.den : Int)

/-- Strict rational ordering `a < b` via cross-multiplication. -/
def lt (a b : QRat) : Prop :=
  a.num * (b.den : Int) < b.num * (a.den : Int)

instance : LE QRat := ⟨le⟩
instance : LT QRat := ⟨lt⟩

instance (a b : QRat) : Decidable (Eqv a b) :=
  inferInstanceAs (Decidable (a.num * (b.den : Int) = b.num * (a.den : Int)))

instance (a b : QRat) : Decidable (a ≤ b) :=
  inferInstanceAs (Decidable (a.num * (b.den : Int) ≤ b.num * (a.den : Int)))

instance (a b : QRat) : Decidable (a < b) :=
  inferInstanceAs (Decidable (a.num * (b.den : Int) < b.num * (a.den : Int)))

def add (a b : QRat) : QRat :=
  ⟨a.num * (b.den : Int) + b.num * (a.den : Int), a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

def neg (a : QRat) : QRat :=
  ⟨-a.num, a.den, a.den_pos⟩

def sub (a b : QRat) : QRat :=
  add a (neg b)

def mul (a b : QRat) : QRat :=
  ⟨a.num * b.num, a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

instance : Add QRat := ⟨add⟩
instance : Neg QRat := ⟨neg⟩
instance : Sub QRat := ⟨sub⟩
instance : Mul QRat := ⟨mul⟩

theorem eqv_refl (a : QRat) : Eqv a a := rfl

theorem eqv_symm {a b : QRat} (h : Eqv a b) : Eqv b a := h.symm

private theorem cancel_pos_right {x y c : Int} (hc : 0 < c) (h : x * c = y * c) : x = y := by
  cases Int.lt_trichotomy x y with
  | inl hlt =>
    have hm : x * c < y * c := Int.mul_lt_mul_of_pos_right hlt hc
    omega
  | inr hrest =>
    cases hrest with
    | inl heq => exact heq
    | inr hgt =>
      have hm : y * c < x * c := Int.mul_lt_mul_of_pos_right hgt hc
      omega

theorem eqv_trans {a b c : QRat} (hab : Eqv a b) (hbc : Eqv b c) : Eqv a c := by
  unfold Eqv at *
  have hb : (0 : Int) < (b.den : Int) := den_int_pos b
  apply cancel_pos_right hb
  have h1 : a.num * (c.den : Int) * (b.den : Int) = a.num * (b.den : Int) * (c.den : Int) := by
    ac_rfl
  have h2 : b.num * (a.den : Int) * (c.den : Int) = b.num * (c.den : Int) * (a.den : Int) := by
    ac_rfl
  have h3 : c.num * (b.den : Int) * (a.den : Int) = c.num * (a.den : Int) * (b.den : Int) := by
    ac_rfl
  rw [h1, hab, h2, hbc, h3]

theorem zero_le_iff (a : QRat) : zero ≤ a ↔ 0 ≤ a.num := by
  change (0 : Int) * (a.den : Int) ≤ a.num * (1 : Int) ↔ 0 ≤ a.num
  simp only [Int.zero_mul, Int.mul_one]

theorem zero_lt_iff (a : QRat) : zero < a ↔ 0 < a.num := by
  change (0 : Int) * (a.den : Int) < a.num * (1 : Int) ↔ 0 < a.num
  simp only [Int.zero_mul, Int.mul_one]

theorem lt_zero_iff (a : QRat) : a < zero ↔ a.num < 0 := by
  change a.num * (1 : Int) < (0 : Int) * (a.den : Int) ↔ a.num < 0
  simp only [Int.mul_one, Int.zero_mul]

theorem two_pos : zero < two := by
  decide

theorem two_nonneg : zero ≤ two := by
  decide

/-- Exact division by a strictly positive rational `b > 0`. -/
def divPos (a b : QRat) (hb : zero < b) : QRat :=
  ⟨a.num * (b.den : Int), a.den * b.num.natAbs, by
    apply Nat.mul_pos a.den_pos
    have hpos : (0 : Int) < b.num := (zero_lt_iff b).mp hb
    omega⟩

theorem natAbs_eq_of_pos {b : QRat} (hb : zero < b) : (b.num.natAbs : Int) = b.num := by
  have hpos : (0 : Int) < b.num := (zero_lt_iff b).mp hb
  omega

/-- Upper division Galois connection: `x <= a / b <-> x * b <= a` for `b > 0`. -/
theorem le_divPos_iff (x a b : QRat) (hb : zero < b) :
    x ≤ divPos a b hb ↔ x * b ≤ a := by
  change x.num * ((a.den * b.num.natAbs : Nat) : Int) ≤ (a.num * (b.den : Int)) * (x.den : Int) ↔
    (x.num * b.num) * (a.den : Int) ≤ a.num * ((x.den * b.den : Nat) : Int)
  simp only [Int.natCast_mul, natAbs_eq_of_pos hb]
  have hL : x.num * ((a.den : Int) * b.num) = (x.num * b.num) * (a.den : Int) := by ac_rfl
  have hR : (a.num * (b.den : Int)) * (x.den : Int) = a.num * ((x.den : Int) * (b.den : Int)) := by ac_rfl
  rw [hL, hR]

/-- Lower division Galois connection: `a / b <= x <-> a <= x * b` for `b > 0`. -/
theorem divPos_le_iff (a b x : QRat) (hb : zero < b) :
    divPos a b hb ≤ x ↔ a ≤ x * b := by
  change (a.num * (b.den : Int)) * (x.den : Int) ≤ x.num * ((a.den * b.num.natAbs : Nat) : Int) ↔
    a.num * ((x.den * b.den : Nat) : Int) ≤ (x.num * b.num) * (a.den : Int)
  simp only [Int.natCast_mul, natAbs_eq_of_pos hb]
  have hL : (a.num * (b.den : Int)) * (x.den : Int) = a.num * ((x.den : Int) * (b.den : Int)) := by ac_rfl
  have hR : x.num * ((a.den : Int) * b.num) = (x.num * b.num) * (a.den : Int) := by ac_rfl
  rw [hL, hR]

theorem not_lt_iff_le (a b : QRat) : ¬ (a < b) ↔ b ≤ a :=
  Int.not_lt

theorem not_le_iff_lt (a b : QRat) : ¬ (a ≤ b) ↔ b < a :=
  Int.not_le

theorem le_refl (a : QRat) : a ≤ a := Int.le_refl _

theorem le_of_lt {a b : QRat} (h : a < b) : a ≤ b := Int.le_of_lt h

theorem le_of_eqv {a b : QRat} (h : Eqv a b) : a ≤ b := by
  change a.num * (b.den : Int) ≤ b.num * (a.den : Int)
  unfold Eqv at h
  omega

theorem le_total (a b : QRat) : a ≤ b ∨ b ≤ a := by
  if h : a ≤ b then
    exact Or.inl h
  else
    exact Or.inr (le_of_lt ((not_le_iff_lt a b).mp h))

theorem le_trans {a b c : QRat} (hab : a ≤ b) (hbc : b ≤ c) : a ≤ c := by
  change a.num * (b.den : Int) ≤ b.num * (a.den : Int) at hab
  change b.num * (c.den : Int) ≤ c.num * (b.den : Int) at hbc
  change a.num * (c.den : Int) ≤ c.num * (a.den : Int)
  have hb : (0 : Int) < (b.den : Int) := den_int_pos b
  have ha : (0 : Int) ≤ (a.den : Int) := den_int_nonneg a
  have hc : (0 : Int) ≤ (c.den : Int) := den_int_nonneg c
  have h1 : a.num * (b.den : Int) * (c.den : Int) ≤ b.num * (a.den : Int) * (c.den : Int) :=
    Int.mul_le_mul_of_nonneg_right hab hc
  have h2 : b.num * (c.den : Int) * (a.den : Int) ≤ c.num * (b.den : Int) * (a.den : Int) :=
    Int.mul_le_mul_of_nonneg_right hbc ha
  have hmid : b.num * (a.den : Int) * (c.den : Int) = b.num * (c.den : Int) * (a.den : Int) := by
    ac_rfl
  have hcomb : a.num * (b.den : Int) * (c.den : Int) ≤ c.num * (b.den : Int) * (a.den : Int) :=
    Int.le_trans h1 (hmid ▸ h2)
  have hl : a.num * (c.den : Int) * (b.den : Int) = a.num * (b.den : Int) * (c.den : Int) := by
    ac_rfl
  have hr : c.num * (a.den : Int) * (b.den : Int) = c.num * (b.den : Int) * (a.den : Int) := by
    ac_rfl
  have hrew : a.num * (c.den : Int) * (b.den : Int) ≤ c.num * (a.den : Int) * (b.den : Int) := by
    rw [hl, hr]
    exact hcomb
  exact Int.le_of_mul_le_mul_right hrew hb

theorem lt_of_lt_of_le {a b c : QRat} (hab : a < b) (hbc : b ≤ c) : a < c := by
  if h : a < c then
    exact h
  else
    have hca : c ≤ a := (not_lt_iff_le a c).mp h
    have hba : b ≤ a := le_trans hbc hca
    have hnot : ¬ (a < b) := (not_lt_iff_le a b).mpr hba
    exact absurd hab hnot

theorem lt_of_le_of_lt {a b c : QRat} (hab : a ≤ b) (hbc : b < c) : a < c := by
  if h : a < c then
    exact h
  else
    have hca : c ≤ a := (not_lt_iff_le a c).mp h
    have hcb : c ≤ b := le_trans hca hab
    have hnot : ¬ (b < c) := (not_lt_iff_le b c).mpr hcb
    exact absurd hbc hnot

theorem le_congr {a₁ a₂ b₁ b₂ : QRat} (ha : Eqv a₁ a₂) (hb : Eqv b₁ b₂) (h : a₁ ≤ b₁) :
    a₂ ≤ b₂ :=
  le_trans (le_of_eqv (eqv_symm ha)) (le_trans h (le_of_eqv hb))

theorem lt_congr {a₁ a₂ b₁ b₂ : QRat} (ha : Eqv a₁ a₂) (hb : Eqv b₁ b₂) (h : a₁ < b₁) :
    a₂ < b₂ :=
  lt_of_le_of_lt (le_of_eqv (eqv_symm ha)) (lt_of_lt_of_le h (le_of_eqv hb))

theorem add_congr {a₁ a₂ b₁ b₂ : QRat} (ha : Eqv a₁ a₂) (hb : Eqv b₁ b₂) :
    Eqv (a₁ + b₁) (a₂ + b₂) := by
  change (a₁.num * (b₁.den : Int) + b₁.num * (a₁.den : Int)) * ((a₂.den * b₂.den : Nat) : Int) =
    (a₂.num * (b₂.den : Int) + b₂.num * (a₂.den : Int)) * ((a₁.den * b₁.den : Nat) : Int)
  unfold Eqv at ha hb
  simp only [Int.natCast_mul, Int.add_mul]
  have hL1 : a₁.num * (b₁.den : Int) * ((a₂.den : Int) * (b₂.den : Int)) =
      (a₁.num * (a₂.den : Int)) * ((b₁.den : Int) * (b₂.den : Int)) := by ac_rfl
  have hR1 : a₂.num * (b₂.den : Int) * ((a₁.den : Int) * (b₁.den : Int)) =
      (a₂.num * (a₁.den : Int)) * ((b₁.den : Int) * (b₂.den : Int)) := by ac_rfl
  have hL2 : b₁.num * (a₁.den : Int) * ((a₂.den : Int) * (b₂.den : Int)) =
      (b₁.num * (b₂.den : Int)) * ((a₁.den : Int) * (a₂.den : Int)) := by ac_rfl
  have hR2 : b₂.num * (a₂.den : Int) * ((a₁.den : Int) * (b₁.den : Int)) =
      (b₂.num * (b₁.den : Int)) * ((a₁.den : Int) * (a₂.den : Int)) := by ac_rfl
  rw [hL1, hR1, ha, hL2, hR2, hb]

theorem neg_congr {a₁ a₂ : QRat} (ha : Eqv a₁ a₂) : Eqv (-a₁) (-a₂) := by
  change (-a₁.num) * (a₂.den : Int) = (-a₂.num) * (a₁.den : Int)
  unfold Eqv at ha
  simp only [Int.neg_mul, ha]

theorem sub_congr {a₁ a₂ b₁ b₂ : QRat} (ha : Eqv a₁ a₂) (hb : Eqv b₁ b₂) :
    Eqv (a₁ - b₁) (a₂ - b₂) :=
  add_congr ha (neg_congr hb)

theorem mul_congr {a₁ a₂ b₁ b₂ : QRat} (ha : Eqv a₁ a₂) (hb : Eqv b₁ b₂) :
    Eqv (a₁ * b₁) (a₂ * b₂) := by
  change (a₁.num * b₁.num) * ((a₂.den * b₂.den : Nat) : Int) =
    (a₂.num * b₂.num) * ((a₁.den * b₁.den : Nat) : Int)
  unfold Eqv at ha hb
  simp only [Int.natCast_mul]
  have hL : (a₁.num * b₁.num) * ((a₂.den : Int) * (b₂.den : Int)) =
      (a₁.num * (a₂.den : Int)) * (b₁.num * (b₂.den : Int)) := by ac_rfl
  have hR : (a₂.num * b₂.num) * ((a₁.den : Int) * (b₁.den : Int)) =
      (a₂.num * (a₁.den : Int)) * (b₂.num * (b₁.den : Int)) := by ac_rfl
  rw [hL, hR, ha, hb]

theorem add_comm_eqv (a b : QRat) : Eqv (a + b) (b + a) := by
  change (a.num * (b.den : Int) + b.num * (a.den : Int)) * ((b.den * a.den : Nat) : Int) =
    (b.num * (a.den : Int) + a.num * (b.den : Int)) * ((a.den * b.den : Nat) : Int)
  simp only [Int.natCast_mul, Int.add_mul]
  ac_rfl

theorem add_assoc_eqv (a b c : QRat) : Eqv ((a + b) + c) (a + (b + c)) := by
  change ((a.num * (b.den : Int) + b.num * (a.den : Int)) * (c.den : Int) +
      c.num * ((a.den * b.den : Nat) : Int)) * ((a.den * (b.den * c.den) : Nat) : Int) =
    (a.num * ((b.den * c.den : Nat) : Int) +
      (b.num * (c.den : Int) + c.num * (b.den : Int)) * (a.den : Int)) *
      (((a.den * b.den) * c.den : Nat) : Int)
  simp only [Int.natCast_mul, Int.add_mul]
  ac_rfl

theorem zero_add_eqv (a : QRat) : Eqv (zero + a) a := by
  change ((0 : Int) * (a.den : Int) + a.num * (1 : Int)) * (a.den : Int) =
    a.num * ((1 * a.den : Nat) : Int)
  simp only [Int.natCast_mul, Int.natCast_one, Int.zero_mul, Int.zero_add, Int.mul_one, Int.one_mul]

theorem add_zero_eqv (a : QRat) : Eqv (a + zero) a :=
  eqv_trans (add_comm_eqv a zero) (zero_add_eqv a)

theorem add_neg_eqv (a : QRat) : Eqv (a + (-a)) zero := by
  change (a.num * (a.den : Int) + (-a.num) * (a.den : Int)) * (1 : Int) =
    (0 : Int) * ((a.den * a.den : Nat) : Int)
  simp only [Int.neg_mul, Int.mul_one, Int.zero_mul]
  omega

theorem sub_self_eqv (a : QRat) : Eqv (a - a) zero :=
  add_neg_eqv a

theorem sub_add_cancel_eqv (a b : QRat) : Eqv ((a - b) + b) a := by
  have h1 : Eqv ((a + (-b)) + b) (a + ((-b) + b)) := add_assoc_eqv a (-b) b
  have h2 : Eqv ((-b) + b) (b + (-b)) := add_comm_eqv (-b) b
  have h3 : Eqv ((-b) + b) zero := eqv_trans h2 (add_neg_eqv b)
  have h4 : Eqv (a + ((-b) + b)) (a + zero) := add_congr (eqv_refl a) h3
  exact eqv_trans h1 (eqv_trans h4 (add_zero_eqv a))

theorem add_sub_cancel_eqv (a b : QRat) : Eqv ((a + b) - b) a := by
  have h1 : Eqv ((a + b) + (-b)) (a + (b + (-b))) := add_assoc_eqv a b (-b)
  have h2 : Eqv (a + (b + (-b))) (a + zero) := add_congr (eqv_refl a) (add_neg_eqv b)
  exact eqv_trans h1 (eqv_trans h2 (add_zero_eqv a))

theorem mul_comm_eqv (a b : QRat) : Eqv (a * b) (b * a) := by
  change (a.num * b.num) * ((b.den * a.den : Nat) : Int) =
    (b.num * a.num) * ((a.den * b.den : Nat) : Int)
  simp only [Int.natCast_mul]
  ac_rfl

theorem mul_assoc_eqv (a b c : QRat) : Eqv ((a * b) * c) (a * (b * c)) := by
  change ((a.num * b.num) * c.num) * ((a.den * (b.den * c.den) : Nat) : Int) =
    (a.num * (b.num * c.num)) * (((a.den * b.den) * c.den : Nat) : Int)
  simp only [Int.natCast_mul]
  ac_rfl

theorem neg_mul_eqv (a b : QRat) : Eqv ((-a) * b) (-(a * b)) := by
  change ((-a.num) * b.num) * ((a.den * b.den : Nat) : Int) =
    (-(a.num * b.num)) * ((a.den * b.den : Nat) : Int)
  simp only [Int.neg_mul]

theorem mul_neg_eqv (a b : QRat) : Eqv (a * (-b)) (-(a * b)) := by
  change (a.num * (-b.num)) * ((a.den * b.den : Nat) : Int) =
    (-(a.num * b.num)) * ((a.den * b.den : Nat) : Int)
  simp only [Int.mul_neg]

theorem left_distrib_eqv (a b c : QRat) : Eqv (a * (b + c)) (a * b + a * c) := by
  change (a.num * (b.num * (c.den : Int) + c.num * (b.den : Int))) *
      (((a.den * b.den) * (a.den * c.den) : Nat) : Int) =
    ((a.num * b.num) * ((a.den * c.den : Nat) : Int) +
      (a.num * c.num) * ((a.den * b.den : Nat) : Int)) *
      ((a.den * (b.den * c.den) : Nat) : Int)
  simp only [Int.natCast_mul, Int.mul_add, Int.add_mul]
  ac_rfl

theorem right_distrib_eqv (a b c : QRat) : Eqv ((a + b) * c) (a * c + b * c) := by
  have h1 : Eqv ((a + b) * c) (c * (a + b)) := mul_comm_eqv (a + b) c
  have h2 : Eqv (c * (a + b)) (c * a + c * b) := left_distrib_eqv c a b
  have h3 : Eqv (c * a + c * b) (a * c + b * c) :=
    add_congr (mul_comm_eqv c a) (mul_comm_eqv c b)
  exact eqv_trans h1 (eqv_trans h2 h3)

theorem neg_neg (a : QRat) : -(-a) = a := by
  cases a with
  | mk n d hd =>
    change (⟨-(-n), d, hd⟩ : QRat) = ⟨n, d, hd⟩
    have hn : -(-n) = n := by omega
    rw [hn]

theorem neg_le_neg_iff (a b : QRat) : -a ≤ -b ↔ b ≤ a := by
  change (-a.num) * (b.den : Int) ≤ (-b.num) * (a.den : Int) ↔
    b.num * (a.den : Int) ≤ a.num * (b.den : Int)
  simp only [Int.neg_mul]
  constructor
  · intro h
    omega
  · intro h
    omega

theorem neg_le_iff (a b : QRat) : -a ≤ b ↔ -b ≤ a := by
  have h := neg_le_neg_iff a (-b)
  rw [neg_neg] at h
  exact h

theorem le_neg_iff (a b : QRat) : a ≤ -b ↔ b ≤ -a := by
  have h := neg_le_neg_iff (-a) b
  rw [neg_neg] at h
  exact h

theorem neg_nonpos_of_nonneg {a : QRat} (ha : zero ≤ a) : -a ≤ zero := by
  rw [zero_le_iff] at ha
  change (-a.num) * (1 : Int) ≤ (0 : Int) * (a.den : Int)
  omega

theorem mul_nonneg {a b : QRat} (ha : zero ≤ a) (hb : zero ≤ b) : zero ≤ a * b := by
  rw [zero_le_iff] at ha hb ⊢
  exact Int.mul_nonneg ha hb

theorem mul_pos {a b : QRat} (ha : zero < a) (hb : zero < b) : zero < a * b := by
  rw [zero_lt_iff] at ha hb ⊢
  exact Int.mul_pos ha hb

theorem add_nonneg {a b : QRat} (ha : zero ≤ a) (hb : zero ≤ b) : zero ≤ a + b := by
  rw [zero_le_iff] at ha hb ⊢
  change 0 ≤ a.num * (b.den : Int) + b.num * (a.den : Int)
  have h1 : (0 : Int) ≤ a.num * (b.den : Int) := Int.mul_nonneg ha (den_int_nonneg b)
  have h2 : (0 : Int) ≤ b.num * (a.den : Int) := Int.mul_nonneg hb (den_int_nonneg a)
  omega

theorem add_pos {a b : QRat} (ha : zero < a) (hb : zero < b) : zero < a + b := by
  rw [zero_lt_iff] at ha hb ⊢
  change 0 < a.num * (b.den : Int) + b.num * (a.den : Int)
  have h1 : (0 : Int) < a.num * (b.den : Int) := Int.mul_pos ha (den_int_pos b)
  have h2 : (0 : Int) < b.num * (a.den : Int) := Int.mul_pos hb (den_int_pos a)
  omega

theorem divPos_nonneg {a b : QRat} (ha : zero ≤ a) (hb : zero < b) : zero ≤ divPos a b hb := by
  rw [zero_le_iff] at ha ⊢
  change 0 ≤ a.num * (b.den : Int)
  exact Int.mul_nonneg ha (den_int_nonneg b)

theorem add_le_add_right {a b : QRat} (hab : a ≤ b) (c : QRat) : a + c ≤ b + c := by
  change (a.num * (c.den : Int) + c.num * (a.den : Int)) * ((b.den * c.den : Nat) : Int) ≤
    (b.num * (c.den : Int) + c.num * (b.den : Int)) * ((a.den * c.den : Nat) : Int)
  change a.num * (b.den : Int) ≤ b.num * (a.den : Int) at hab
  simp only [Int.natCast_mul, Int.add_mul]
  have hc2 : (0 : Int) ≤ (c.den : Int) * (c.den : Int) :=
    Int.mul_nonneg (den_int_nonneg c) (den_int_nonneg c)
  have hm : (a.num * (b.den : Int)) * ((c.den : Int) * (c.den : Int)) ≤
      (b.num * (a.den : Int)) * ((c.den : Int) * (c.den : Int)) :=
    Int.mul_le_mul_of_nonneg_right hab hc2
  have hL1 : a.num * (c.den : Int) * ((b.den : Int) * (c.den : Int)) =
      (a.num * (b.den : Int)) * ((c.den : Int) * (c.den : Int)) := by ac_rfl
  have hR1 : b.num * (c.den : Int) * ((a.den : Int) * (c.den : Int)) =
      (b.num * (a.den : Int)) * ((c.den : Int) * (c.den : Int)) := by ac_rfl
  have hL2 : c.num * (a.den : Int) * ((b.den : Int) * (c.den : Int)) =
      c.num * (b.den : Int) * ((a.den : Int) * (c.den : Int)) := by ac_rfl
  rw [hL1, hR1, hL2]
  omega

theorem add_le_add_left (c : QRat) {a b : QRat} (hab : a ≤ b) : c + a ≤ c + b :=
  le_congr (add_comm_eqv a c) (add_comm_eqv b c) (add_le_add_right hab c)

theorem add_le_add {a b c d : QRat} (h1 : a ≤ b) (h2 : c ≤ d) : a + c ≤ b + d :=
  le_trans (add_le_add_right h1 c) (add_le_add_left b h2)

theorem sub_le_iff_le_add (a b c : QRat) : a - b ≤ c ↔ a ≤ c + b := by
  constructor
  · intro h
    have h1 : (a - b) + b ≤ c + b := add_le_add_right h b
    exact le_congr (sub_add_cancel_eqv a b) (eqv_refl (c + b)) h1
  · intro h
    have h1 : a - b ≤ (c + b) - b := add_le_add_right h (-b)
    exact le_congr (eqv_refl (a - b)) (add_sub_cancel_eqv c b) h1

theorem le_sub_iff_add_le (a b c : QRat) : a ≤ b - c ↔ a + c ≤ b := by
  constructor
  · intro h
    have h1 : a + c ≤ (b - c) + c := add_le_add_right h c
    exact le_congr (eqv_refl (a + c)) (sub_add_cancel_eqv b c) h1
  · intro h
    have h1 : (a + c) - c ≤ b - c := add_le_add_right h (-c)
    exact le_congr (add_sub_cancel_eqv a c) (eqv_refl (b - c)) h1

theorem mul_le_mul_of_nonneg_left {c a b : QRat} (hc : zero ≤ c) (hab : a ≤ b) :
    c * a ≤ c * b := by
  rw [zero_le_iff] at hc
  change (c.num * a.num) * ((c.den * b.den : Nat) : Int) ≤
    (c.num * b.num) * ((c.den * a.den : Nat) : Int)
  change a.num * (b.den : Int) ≤ b.num * (a.den : Int) at hab
  simp only [Int.natCast_mul]
  have hfactor : (0 : Int) ≤ c.num * (c.den : Int) := Int.mul_nonneg hc (den_int_nonneg c)
  have hm : (c.num * (c.den : Int)) * (a.num * (b.den : Int)) ≤
      (c.num * (c.den : Int)) * (b.num * (a.den : Int)) :=
    Int.mul_le_mul_of_nonneg_left hab hfactor
  have hL : (c.num * a.num) * ((c.den : Int) * (b.den : Int)) =
      (c.num * (c.den : Int)) * (a.num * (b.den : Int)) := by ac_rfl
  have hR : (c.num * b.num) * ((c.den : Int) * (a.den : Int)) =
      (c.num * (c.den : Int)) * (b.num * (a.den : Int)) := by ac_rfl
  rw [hL, hR]
  exact hm

theorem mul_le_mul_of_nonneg_right {a b c : QRat} (hab : a ≤ b) (hc : zero ≤ c) :
    a * c ≤ b * c :=
  le_congr (mul_comm_eqv c a) (mul_comm_eqv c b) (mul_le_mul_of_nonneg_left hc hab)

theorem le_of_mul_le_mul_left {c a b : QRat} (hc : zero < c) (h : c * a ≤ c * b) :
    a ≤ b := by
  rw [zero_lt_iff] at hc
  change (c.num * a.num) * ((c.den * b.den : Nat) : Int) ≤
    (c.num * b.num) * ((c.den * a.den : Nat) : Int) at h
  change a.num * (b.den : Int) ≤ b.num * (a.den : Int)
  simp only [Int.natCast_mul] at h
  have hfactor : (0 : Int) < c.num * (c.den : Int) := Int.mul_pos hc (den_int_pos c)
  have hL : (c.num * a.num) * ((c.den : Int) * (b.den : Int)) =
      (a.num * (b.den : Int)) * (c.num * (c.den : Int)) := by ac_rfl
  have hR : (c.num * b.num) * ((c.den : Int) * (a.den : Int)) =
      (b.num * (a.den : Int)) * (c.num * (c.den : Int)) := by ac_rfl
  rw [hL, hR] at h
  exact Int.le_of_mul_le_mul_right h hfactor

/-- Constructive absolute value on `QRat`. -/
def abs (a : QRat) : QRat :=
  if a < zero then -a else a

theorem abs_nonneg (a : QRat) : zero ≤ abs a := by
  unfold abs
  if h : a < zero then
    simp only [h, ↓reduceIte]
    have hle : a ≤ zero := le_of_lt h
    exact (neg_le_neg_iff zero a).mpr hle
  else
    simp only [h, ↓reduceIte]
    exact (not_lt_iff_le a zero).mp h

theorem le_abs_self (a : QRat) : a ≤ abs a := by
  unfold abs
  if h : a < zero then
    simp only [h, ↓reduceIte]
    have hle : a ≤ zero := le_of_lt h
    have h0 : zero ≤ -a := (neg_le_neg_iff zero a).mpr hle
    exact le_trans hle h0
  else
    simp only [h, ↓reduceIte]
    exact le_refl a

theorem neg_le_abs_self (a : QRat) : -a ≤ abs a := by
  unfold abs
  if h : a < zero then
    simp only [h, ↓reduceIte]
    exact le_refl (-a)
  else
    simp only [h, ↓reduceIte]
    have h0 : zero ≤ a := (not_lt_iff_le a zero).mp h
    exact le_trans (neg_nonpos_of_nonneg h0) h0

theorem abs_le_iff (a b : QRat) : abs a ≤ b ↔ (-b ≤ a ∧ a ≤ b) := by
  unfold abs
  if h : a < zero then
    simp only [h, ↓reduceIte]
    constructor
    · intro hab
      have h1 : -b ≤ a := (neg_le_iff a b).mp hab
      have hle : a ≤ zero := le_of_lt h
      have h0 : zero ≤ -a := (neg_le_neg_iff zero a).mpr hle
      exact ⟨h1, le_trans (le_trans hle h0) hab⟩
    · intro ⟨h1, _⟩
      exact (neg_le_iff a b).mpr h1
  else
    simp only [h, ↓reduceIte]
    constructor
    · intro hab
      have h0 : zero ≤ a := (not_lt_iff_le a zero).mp h
      have hba : -b ≤ -a := (neg_le_neg_iff b a).mpr hab
      exact ⟨le_trans hba (le_trans (neg_nonpos_of_nonneg h0) h0), hab⟩
    · intro ⟨_, h2⟩
      exact h2

theorem abs_congr {a b : QRat} (h : Eqv a b) : Eqv (abs a) (abs b) := by
  unfold abs
  if ha : a < zero then
    have hb : b < zero := lt_congr h (eqv_refl zero) ha
    simp only [ha, hb, ↓reduceIte]
    exact neg_congr h
  else
    have hb : ¬ (b < zero) := by
      intro hbz
      exact ha (lt_congr (eqv_symm h) (eqv_refl zero) hbz)
    simp only [ha, hb, ↓reduceIte]
    exact h

theorem abs_neg_eqv (a : QRat) : Eqv (abs (-a)) (abs a) := by
  have h1 : abs (-a) ≤ abs a := by
    rw [abs_le_iff]
    exact ⟨(neg_le_neg_iff (abs a) a).mpr (le_abs_self a), neg_le_abs_self a⟩
  have h2 : abs a ≤ abs (-a) := by
    rw [abs_le_iff]
    have hna : -(-a) = a := neg_neg a
    have hp : a ≤ abs (-a) := by
      have h' := neg_le_abs_self (-a)
      rw [hna] at h'
      exact h'
    have hm : -abs (-a) ≤ a := (neg_le_iff (abs (-a)) a).mpr (le_abs_self (-a))
    exact ⟨hm, hp⟩
  change (abs (-a)).num * ((abs a).den : Int) = (abs a).num * ((abs (-a)).den : Int)
  change (abs (-a)).num * ((abs a).den : Int) ≤ (abs a).num * ((abs (-a)).den : Int) at h1
  change (abs a).num * ((abs (-a)).den : Int) ≤ (abs (-a)).num * ((abs a).den : Int) at h2
  omega

theorem abs_sub_comm_eqv (a b : QRat) : Eqv (abs (a - b)) (abs (b - a)) := by
  have hneg : Eqv (-(a - b)) (b - a) := by
    change (-(a.num * (b.den : Int) + (-b.num) * (a.den : Int))) * ((b.den * a.den : Nat) : Int) =
      (b.num * (a.den : Int) + (-a.num) * (b.den : Int)) * ((a.den * b.den : Nat) : Int)
    simp only [Int.natCast_mul, Int.neg_add, Int.neg_mul, Int.neg_neg, Int.add_mul]
    ac_rfl
  exact eqv_trans (eqv_symm (abs_neg_eqv (a - b))) (abs_congr hneg)

theorem abs_add_le (a b : QRat) : abs (a + b) ≤ abs a + abs b := by
  rw [abs_le_iff]
  have hpos : a + b ≤ abs a + abs b := add_le_add (le_abs_self a) (le_abs_self b)
  have hneg1 : (-a) + (-b) ≤ abs a + abs b := add_le_add (neg_le_abs_self a) (neg_le_abs_self b)
  have hneg_eqv : Eqv (-(a + b)) ((-a) + (-b)) := by
    change (-(a.num * (b.den : Int) + b.num * (a.den : Int))) * ((a.den * b.den : Nat) : Int) =
      ((-a.num) * (b.den : Int) + (-b.num) * (a.den : Int)) * ((a.den * b.den : Nat) : Int)
    simp only [Int.neg_add, Int.neg_mul]
  have hneg2 : -(a + b) ≤ abs a + abs b :=
    le_congr (eqv_symm hneg_eqv) (eqv_refl (abs a + abs b)) hneg1
  exact ⟨(neg_le_iff (abs a + abs b) (a + b)).mpr hneg2, hpos⟩

/-- Constructive rational minimum and maximum. -/
def min (a b : QRat) : QRat :=
  if a ≤ b then a else b

def max (a b : QRat) : QRat :=
  if a ≤ b then b else a

theorem min_le_left (a b : QRat) : min a b ≤ a := by
  unfold min
  if h : a ≤ b then
    simp only [h, ↓reduceIte]
    exact le_refl a
  else
    simp only [h, ↓reduceIte]
    exact le_of_lt ((not_le_iff_lt a b).mp h)

theorem min_le_right (a b : QRat) : min a b ≤ b := by
  unfold min
  if h : a ≤ b then
    simp only [h, ↓reduceIte]
  else
    simp only [h, ↓reduceIte]
    exact le_refl b

theorem le_min_iff (x a b : QRat) : x ≤ min a b ↔ (x ≤ a ∧ x ≤ b) := by
  unfold min
  if hab : a ≤ b then
    simp only [hab, ↓reduceIte]
    constructor
    · intro hxa
      exact ⟨hxa, le_trans hxa hab⟩
    · intro ⟨hxa, _⟩
      exact hxa
  else
    simp only [hab, ↓reduceIte]
    have hba : b ≤ a := le_of_lt ((not_le_iff_lt a b).mp hab)
    constructor
    · intro hxb
      exact ⟨le_trans hxb hba, hxb⟩
    · intro ⟨_, hxb⟩
      exact hxb

theorem le_max_left (a b : QRat) : a ≤ max a b := by
  unfold max
  if h : a ≤ b then
    simp only [h, ↓reduceIte]
  else
    simp only [h, ↓reduceIte]
    exact le_refl a

theorem le_max_right (a b : QRat) : b ≤ max a b := by
  unfold max
  if h : a ≤ b then
    simp only [h, ↓reduceIte]
    exact le_refl b
  else
    simp only [h, ↓reduceIte]
    exact le_of_lt ((not_le_iff_lt a b).mp h)

theorem max_le_iff (a b x : QRat) : max a b ≤ x ↔ (a ≤ x ∧ b ≤ x) := by
  unfold max
  if hab : a ≤ b then
    simp only [hab, ↓reduceIte]
    constructor
    · intro hbx
      exact ⟨le_trans hab hbx, hbx⟩
    · intro ⟨_, hbx⟩
      exact hbx
  else
    simp only [hab, ↓reduceIte]
    have hba : b ≤ a := le_of_lt ((not_le_iff_lt a b).mp hab)
    constructor
    · intro hax
      exact ⟨hax, le_trans hba hax⟩
    · intro ⟨hax, _⟩
      exact hax

/-- Closed-interval projection returning `x` syntactically unchanged when `lo <= x <= hi`. -/
def clamp (lo hi x : QRat) : QRat :=
  if x < lo then lo
  else if hi < x then hi
  else x

theorem clamp_ge_lo {lo hi : QRat} (h : lo ≤ hi) (x : QRat) : lo ≤ clamp lo hi x := by
  unfold clamp
  if h1 : x < lo then
    simp only [h1, ↓reduceIte]
    exact le_refl lo
  else
    simp only [h1, ↓reduceIte]
    if h2 : hi < x then
      simp only [h2, ↓reduceIte]
      exact h
    else
      simp only [h2, ↓reduceIte]
      exact (not_lt_iff_le x lo).mp h1

theorem clamp_le_hi {lo hi : QRat} (h : lo ≤ hi) (x : QRat) : clamp lo hi x ≤ hi := by
  unfold clamp
  if h1 : x < lo then
    simp only [h1, ↓reduceIte]
    exact h
  else
    simp only [h1, ↓reduceIte]
    if h2 : hi < x then
      simp only [h2, ↓reduceIte]
      exact le_refl hi
    else
      simp only [h2, ↓reduceIte]
      exact (not_lt_iff_le hi x).mp h2

theorem clamp_id_of_mem {lo hi x : QRat} (hlo : lo ≤ x) (hhi : x ≤ hi) :
    clamp lo hi x = x := by
  unfold clamp
  have h1 : ¬ (x < lo) := (not_lt_iff_le x lo).mpr hlo
  have h2 : ¬ (hi < x) := (not_lt_iff_le hi x).mpr hhi
  simp only [h1, h2, ↓reduceIte]

theorem clamp_idempotent {lo hi : QRat} (h : lo ≤ hi) (x : QRat) :
    clamp lo hi (clamp lo hi x) = clamp lo hi x :=
  clamp_id_of_mem (clamp_ge_lo h x) (clamp_le_hi h x)

theorem clamp_monotone {lo hi x y : QRat} (h : lo ≤ hi) (hxy : x ≤ y) :
    clamp lo hi x ≤ clamp lo hi y := by
  unfold clamp
  if hxlo : x < lo then
    simp only [hxlo, ↓reduceIte]
    exact clamp_ge_lo h y
  else
    simp only [hxlo, ↓reduceIte]
    have hlox : lo ≤ x := (not_lt_iff_le x lo).mp hxlo
    have hloy : lo ≤ y := le_trans hlox hxy
    have hylo : ¬ (y < lo) := (not_lt_iff_le y lo).mpr hloy
    simp only [hylo, ↓reduceIte]
    if hhix : hi < x then
      have hhiy : hi < y := lt_of_lt_of_le hhix hxy
      simp only [hhix, hhiy, ↓reduceIte]
      exact le_refl hi
    else
      simp only [hhix, ↓reduceIte]
      have hxhi : x ≤ hi := (not_lt_iff_le hi x).mp hhix
      if hhiy : hi < y then
        simp only [hhiy, ↓reduceIte]
        exact hxhi
      else
        simp only [hhiy, ↓reduceIte]
        exact hxy

private theorem clamp_sub_le_of_le {lo hi x y : QRat} (h : lo ≤ hi) (hxy : x ≤ y) :
    clamp lo hi y - clamp lo hi x ≤ y - x := by
  have h1 : clamp lo hi y ≤ y ∨ (y < lo ∧ clamp lo hi y = lo) := by
    if hylo : y < lo then
      exact Or.inr ⟨hylo, by unfold clamp; simp only [hylo, ↓reduceIte]⟩
    else if hhiy : hi < y then
      exact Or.inl (by unfold clamp; simp only [hylo, hhiy, ↓reduceIte]; exact le_of_lt hhiy)
    else
      exact Or.inl (by unfold clamp; simp only [hylo, hhiy, ↓reduceIte]; exact le_refl y)
  cases h1 with
  | inr hpair =>
    rcases hpair with ⟨hylo, heqy⟩
    have hxlo : x < lo := lt_of_le_of_lt hxy hylo
    have heqx : clamp lo hi x = lo := by
      unfold clamp
      simp only [hxlo, ↓reduceIte]
    rw [heqy, heqx]
    have h0 : zero ≤ y - x := by
      have h' : x + zero ≤ y := le_congr (eqv_symm (add_zero_eqv x)) (eqv_refl y) hxy
      have h'' : zero + x ≤ y := le_congr (add_comm_eqv x zero) (eqv_refl y) h'
      exact (le_sub_iff_add_le zero y x).mpr h''
    exact le_congr (eqv_symm (sub_self_eqv lo)) (eqv_refl (y - x)) h0
  | inl hcy_le_y =>
    have h2 : x ≤ clamp lo hi x ∨ (hi < x ∧ clamp lo hi x = hi) := by
      if hxlo : x < lo then
        exact Or.inl (by unfold clamp; simp only [hxlo, ↓reduceIte]; exact le_of_lt hxlo)
      else if hhix : hi < x then
        exact Or.inr ⟨hhix, by unfold clamp; simp only [hxlo, hhix, ↓reduceIte]⟩
      else
        exact Or.inl (by unfold clamp; simp only [hxlo, hhix, ↓reduceIte]; exact le_refl x)
    cases h2 with
    | inr hpair2 =>
      rcases hpair2 with ⟨hhix, heqx⟩
      have hhiy : hi < y := lt_of_lt_of_le hhix hxy
      have hylo_not : ¬ (y < lo) :=
        (not_lt_iff_le y lo).mpr (le_trans h (le_of_lt hhiy))
      have heqy : clamp lo hi y = hi := by
        unfold clamp
        simp only [hylo_not, hhiy, ↓reduceIte]
      rw [heqy, heqx]
      have h0 : zero ≤ y - x := by
        have h' : x + zero ≤ y := le_congr (eqv_symm (add_zero_eqv x)) (eqv_refl y) hxy
        have h'' : zero + x ≤ y := le_congr (add_comm_eqv x zero) (eqv_refl y) h'
        exact (le_sub_iff_add_le zero y x).mpr h''
      exact le_congr (eqv_symm (sub_self_eqv hi)) (eqv_refl (y - x)) h0
    | inl hx_le_cx =>
      have hneg : -(clamp lo hi x) ≤ -x := (neg_le_neg_iff (clamp lo hi x) x).mpr hx_le_cx
      exact add_le_add hcy_le_y hneg

/-- Interval clamping is 1-Lipschitz non-expansive on `QRat`. -/
theorem clamp_nonexpansive {lo hi : QRat} (h : lo ≤ hi) (x y : QRat) :
    abs (clamp lo hi x - clamp lo hi y) ≤ abs (x - y) := by
  cases le_total x y with
  | inl hxy =>
    have hge : clamp lo hi x ≤ clamp lo hi y := clamp_monotone h hxy
    have h0_cy_cx : zero ≤ clamp lo hi y - clamp lo hi x := by
      have h' : zero + clamp lo hi x ≤ clamp lo hi y :=
        le_congr (eqv_symm (zero_add_eqv (clamp lo hi x))) (eqv_refl (clamp lo hi y)) hge
      exact (le_sub_iff_add_le zero (clamp lo hi y) (clamp lo hi x)).mpr h'
    have habs_L : Eqv (abs (clamp lo hi y - clamp lo hi x)) (clamp lo hi y - clamp lo hi x) := by
      unfold abs
      have hnot : ¬ (clamp lo hi y - clamp lo hi x < zero) :=
        (not_lt_iff_le (clamp lo hi y - clamp lo hi x) zero).mpr h0_cy_cx
      simp only [hnot, ↓reduceIte]
      exact eqv_refl _
    have hstep : clamp lo hi y - clamp lo hi x ≤ y - x := clamp_sub_le_of_le h hxy
    have hstep2 : abs (clamp lo hi y - clamp lo hi x) ≤ abs (y - x) :=
      le_trans (le_congr (eqv_symm habs_L) (eqv_refl _) hstep) (le_abs_self (y - x))
    exact le_congr (abs_sub_comm_eqv (clamp lo hi y) (clamp lo hi x))
      (abs_sub_comm_eqv y x) hstep2
  | inr hyx =>
    have hge : clamp lo hi y ≤ clamp lo hi x := clamp_monotone h hyx
    have h0_cx_cy : zero ≤ clamp lo hi x - clamp lo hi y := by
      have h' : zero + clamp lo hi y ≤ clamp lo hi x :=
        le_congr (eqv_symm (zero_add_eqv (clamp lo hi y))) (eqv_refl (clamp lo hi x)) hge
      exact (le_sub_iff_add_le zero (clamp lo hi x) (clamp lo hi y)).mpr h'
    have habs_L : Eqv (abs (clamp lo hi x - clamp lo hi y)) (clamp lo hi x - clamp lo hi y) := by
      unfold abs
      have hnot : ¬ (clamp lo hi x - clamp lo hi y < zero) :=
        (not_lt_iff_le (clamp lo hi x - clamp lo hi y) zero).mpr h0_cx_cy
      simp only [hnot, ↓reduceIte]
      exact eqv_refl _
    have hstep : clamp lo hi x - clamp lo hi y ≤ x - y := clamp_sub_le_of_le h hyx
    exact le_trans (le_congr (eqv_symm habs_L) (eqv_refl _) hstep) (le_abs_self (x - y))

/-- Clamping `uNom + uRes` deviates from safe `uNom` by at most `|uRes|`. -/
theorem clamp_deviation_le_residual {lo hi uNom uRes : QRat}
    (hlo : lo ≤ uNom) (hhi : uNom ≤ hi) :
    abs (clamp lo hi (uNom + uRes) - uNom) ≤ abs uRes := by
  have hbound : lo ≤ hi := le_trans hlo hhi
  have hid : clamp lo hi uNom = uNom := clamp_id_of_mem hlo hhi
  have hnonexp : abs (clamp lo hi (uNom + uRes) - clamp lo hi uNom) ≤
      abs ((uNom + uRes) - uNom) := clamp_nonexpansive hbound (uNom + uRes) uNom
  rw [hid] at hnonexp
  have hcancel : Eqv ((uNom + uRes) - uNom) uRes := by
    have hcomm : Eqv ((uNom + uRes) - uNom) ((uRes + uNom) - uNom) :=
      sub_congr (add_comm_eqv uNom uRes) (eqv_refl uNom)
    exact eqv_trans hcomm (add_sub_cancel_eqv uRes uNom)
  exact le_congr (eqv_refl _) (abs_congr hcancel) hnonexp

end QRat

infix:50 " ≈ℚ " => QRat.Eqv

end CadPegSafety
