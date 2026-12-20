import CadPegSafety.WhitneyJamming

/-
# Formally Verified Residual RL Contact-Force and No-Jamming Safety Shield

Constructive formalization of the runtime compliance wrench projection shield
`projectShield` clamping any neural residual action `u_nom + u_res` onto the
coupled 5-constraint safe assembly wrench polytope:
1. Axial wrist and downward insertion bounds `F_z_min <= F_z <= F_z_max`
2. Lateral wrist structural limit `|F_x| <= F_x_max`
3. Wrist bending moment limit `|M_theta| <= M_max`
4. Coulomb lateral-to-axial friction-cone bound `mu * |F_x| <= F_z`
5. Whitney two-point no-jamming diamond
   `|2 * mu * M_theta + mu * (L + 2 * mu * R) * F_x| <= L * F_z`

Also includes constructive mutant refutations proving that both naive box
clamping and decoupled friction-cone clamping admit wedging or jamming states
that `projectShield` strictly eliminates.
-/

namespace CadPegSafety

/-- Planar 3-component compliance wrench command `(F_x, F_z, M_theta)`. -/
structure Wrench where
  fx : QRat
  fz : QRat
  mTheta : QRat
  deriving DecidableEq, Repr

namespace Wrench

def zero : Wrench := ⟨QRat.zero, QRat.zero, QRat.zero⟩

def add (u v : Wrench) : Wrench :=
  ⟨u.fx + v.fx, u.fz + v.fz, u.mTheta + v.mTheta⟩

def Eqv (u v : Wrench) : Prop :=
  (u.fx ≈ℚ v.fx) ∧ (u.fz ≈ℚ v.fz) ∧ (u.mTheta ≈ℚ v.mTheta)

end Wrench

/-- Validated CAD contact-safety shield specification in the wedging-free regime. -/
structure ShieldSpec where
  mu : QRat
  radius : QRat
  depth : QRat
  fzMin : QRat
  fzMax : QRat
  fxMax : QRat
  mMax : QRat
  mu_pos : QRat.zero < mu
  radius_pos : QRat.zero < radius
  wedge_free_depth : QRat.two * radius * mu < depth
  fzMin_nonneg : QRat.zero ≤ fzMin
  fz_bounds_ordered : fzMin ≤ fzMax
  fxMax_nonneg : QRat.zero ≤ fxMax
  mMax_nonneg : QRat.zero ≤ mMax

namespace ShieldSpec

theorem depth_pos (P : ShieldSpec) : QRat.zero < P.depth := by
  have hcrit : QRat.zero < QRat.two * P.radius * P.mu :=
    QRat.mul_pos (QRat.mul_pos QRat.two_pos P.radius_pos) P.mu_pos
  exact QRat.lt_of_lt_of_le hcrit (QRat.le_of_lt P.wedge_free_depth)

def twoMu (P : ShieldSpec) : QRat :=
  QRat.two * P.mu

theorem twoMu_pos (P : ShieldSpec) : QRat.zero < P.twoMu :=
  QRat.mul_pos QRat.two_pos P.mu_pos

def leverArm (P : ShieldSpec) : QRat :=
  P.depth + QRat.two * P.mu * P.radius

theorem leverArm_pos (P : ShieldSpec) : QRat.zero < P.leverArm :=
  QRat.add_pos P.depth_pos
    (QRat.mul_pos (QRat.mul_pos QRat.two_pos P.mu_pos) P.radius_pos)

def jamSlope (P : ShieldSpec) : QRat :=
  P.mu * P.leverArm

theorem jamSlope_pos (P : ShieldSpec) : QRat.zero < P.jamSlope :=
  QRat.mul_pos P.mu_pos P.leverArm_pos

end ShieldSpec

/-- Full 5-invariant safe compliance wrench predicate. -/
def SafeWrench (P : ShieldSpec) (u : Wrench) : Prop :=
  (P.fzMin ≤ u.fz ∧ u.fz ≤ P.fzMax) ∧
  QRat.abs u.fx ≤ P.fxMax ∧
  QRat.abs u.mTheta ≤ P.mMax ∧
  P.mu * QRat.abs u.fx ≤ u.fz ∧
  QRat.abs (P.twoMu * u.mTheta + P.jamSlope * u.fx) ≤ P.depth * u.fz

/-- Necessary and sufficient lateral bound ensuring a non-empty jamming-free moment corridor. -/
def lateralBound (P : ShieldSpec) (fzHat : QRat) : QRat :=
  let coneBound := QRat.divPos fzHat P.mu P.mu_pos
  let jamFeasibleBound :=
    QRat.divPos (P.depth * fzHat + P.twoMu * P.mMax) P.jamSlope P.jamSlope_pos
  QRat.min P.fxMax (QRat.min coneBound jamFeasibleBound)

/-- Lower coupled moment limit at clamped `(fxHat, fzHat)`. -/
def momentLo (P : ShieldSpec) (fxHat fzHat : QRat) : QRat :=
  let jamLo := QRat.divPos (-(P.depth * fzHat) - P.jamSlope * fxHat) P.twoMu P.twoMu_pos
  QRat.max (-P.mMax) jamLo

/-- Upper coupled moment limit at clamped `(fxHat, fzHat)`. -/
def momentHi (P : ShieldSpec) (fxHat fzHat : QRat) : QRat :=
  let jamHi := QRat.divPos (P.depth * fzHat - P.jamSlope * fxHat) P.twoMu P.twoMu_pos
  QRat.min P.mMax jamHi

/-- Exact 3-stage sequential polytope projection safety shield. -/
def projectShield (P : ShieldSpec) (u : Wrench) : Wrench :=
  let fzHat := QRat.clamp P.fzMin P.fzMax u.fz
  let bx := lateralBound P fzHat
  let fxHat := QRat.clamp (-bx) bx u.fx
  let mLo := momentLo P fxHat fzHat
  let mHi := momentHi P fxHat fzHat
  let mHat := QRat.clamp mLo mHi u.mTheta
  ⟨fxHat, fzHat, mHat⟩

/-- Residual RL action-shielding wrapper around nominal CAD trajectory command `uNom`. -/
def shieldResidual (P : ShieldSpec) (uNom uRes : Wrench) : Wrench :=
  projectShield P (Wrench.add uNom uRes)

theorem lateralBound_nonneg (P : ShieldSpec) {fzHat : QRat} (hfz : QRat.zero ≤ fzHat) :
    QRat.zero ≤ lateralBound P fzHat := by
  unfold lateralBound
  rw [QRat.le_min_iff]
  refine ⟨P.fxMax_nonneg, ?_⟩
  rw [QRat.le_min_iff]
  refine ⟨QRat.divPos_nonneg hfz P.mu_pos, ?_⟩
  apply QRat.divPos_nonneg _ P.jamSlope_pos
  exact QRat.add_nonneg
    (QRat.mul_nonneg (QRat.le_of_lt P.depth_pos) hfz)
    (QRat.mul_nonneg (QRat.le_of_lt P.twoMu_pos) P.mMax_nonneg)

theorem lateralBound_neg_le_self (P : ShieldSpec) {fzHat : QRat} (hfz : QRat.zero ≤ fzHat) :
    -(lateralBound P fzHat) ≤ lateralBound P fzHat := by
  have h0 : QRat.zero ≤ lateralBound P fzHat := lateralBound_nonneg P hfz
  exact QRat.le_trans (QRat.neg_nonpos_of_nonneg h0) h0

/-- Coupled moment corridor `[momentLo, momentHi]` is guaranteed non-empty after Stage 2. -/
theorem momentBounds_ordered (P : ShieldSpec) {fxHat fzHat : QRat}
    (hfz : QRat.zero ≤ fzHat)
    (hfx_lo : -(lateralBound P fzHat) ≤ fxHat)
    (hfx_hi : fxHat ≤ lateralBound P fzHat) :
    momentLo P fxHat fzHat ≤ momentHi P fxHat fzHat := by
  unfold momentLo momentHi
  rw [QRat.max_le_iff]
  have hjam_bound : lateralBound P fzHat ≤
      QRat.divPos (P.depth * fzHat + P.twoMu * P.mMax) P.jamSlope P.jamSlope_pos := by
    unfold lateralBound
    exact QRat.le_trans (QRat.min_le_right _ _) (QRat.min_le_right _ _)
  constructor
  · rw [QRat.le_min_iff]
    refine ⟨?_, ?_⟩
    · exact QRat.le_trans (QRat.neg_nonpos_of_nonneg P.mMax_nonneg) P.mMax_nonneg
    · rw [QRat.le_divPos_iff _ _ _ P.twoMu_pos]
      have hfx_le : fxHat ≤
          QRat.divPos (P.depth * fzHat + P.twoMu * P.mMax) P.jamSlope P.jamSlope_pos :=
        QRat.le_trans hfx_hi hjam_bound
      have hprod : fxHat * P.jamSlope ≤ P.depth * fzHat + P.twoMu * P.mMax :=
        (QRat.le_divPos_iff _ _ _ P.jamSlope_pos).mp hfx_le
      have hprod' : P.jamSlope * fxHat ≤ P.depth * fzHat + P.twoMu * P.mMax :=
        QRat.le_congr (QRat.mul_comm_eqv fxHat P.jamSlope) (QRat.eqv_refl _) hprod
      have hrew : ((-P.mMax) * P.twoMu + P.jamSlope * fxHat) ≈ℚ
          (P.jamSlope * fxHat - P.twoMu * P.mMax) := by
        have h1 : ((-P.mMax) * P.twoMu) ≈ℚ (-(P.twoMu * P.mMax)) :=
          QRat.eqv_trans (QRat.neg_mul_eqv P.mMax P.twoMu)
            (QRat.neg_congr (QRat.mul_comm_eqv P.mMax P.twoMu))
        exact QRat.eqv_trans (QRat.add_congr h1 (QRat.eqv_refl _))
          (QRat.add_comm_eqv (-(P.twoMu * P.mMax)) (P.jamSlope * fxHat))
      have hsub : P.jamSlope * fxHat - P.twoMu * P.mMax ≤ P.depth * fzHat :=
        (QRat.sub_le_iff_le_add _ _ _).mpr hprod'
      have hadd : (-P.mMax) * P.twoMu + P.jamSlope * fxHat ≤ P.depth * fzHat :=
        QRat.le_congr (QRat.eqv_symm hrew) (QRat.eqv_refl _) hsub
      exact (QRat.le_sub_iff_add_le _ _ _).mpr hadd
  · rw [QRat.le_min_iff]
    refine ⟨?_, ?_⟩
    · rw [QRat.divPos_le_iff _ _ _ P.twoMu_pos]
      have hneg_fx_le : -fxHat ≤
          QRat.divPos (P.depth * fzHat + P.twoMu * P.mMax) P.jamSlope P.jamSlope_pos :=
        QRat.le_trans ((QRat.neg_le_iff fxHat (lateralBound P fzHat)).mpr hfx_lo) hjam_bound
      have hprod : (-fxHat) * P.jamSlope ≤ P.depth * fzHat + P.twoMu * P.mMax :=
        (QRat.le_divPos_iff _ _ _ P.jamSlope_pos).mp hneg_fx_le
      have hprod' : -(P.jamSlope * fxHat) ≤ P.depth * fzHat + P.twoMu * P.mMax := by
        have h1 : ((-fxHat) * P.jamSlope) ≈ℚ (-(P.jamSlope * fxHat)) :=
          QRat.eqv_trans (QRat.neg_mul_eqv fxHat P.jamSlope)
            (QRat.neg_congr (QRat.mul_comm_eqv fxHat P.jamSlope))
        exact QRat.le_congr h1 (QRat.eqv_refl _) hprod
      have hstep : -(P.depth * fzHat) + (-(P.jamSlope * fxHat)) ≤
          -(P.depth * fzHat) + (P.depth * fzHat + P.twoMu * P.mMax) :=
        QRat.add_le_add_left (-(P.depth * fzHat)) hprod'
      have hrhs : (-(P.depth * fzHat) + (P.depth * fzHat + P.twoMu * P.mMax)) ≈ℚ
          (P.mMax * P.twoMu) := by
        have h1 := QRat.eqv_symm
          (QRat.add_assoc_eqv (-(P.depth * fzHat)) (P.depth * fzHat) (P.twoMu * P.mMax))
        have h2 : (-(P.depth * fzHat) + P.depth * fzHat) ≈ℚ QRat.zero :=
          QRat.eqv_trans (QRat.add_comm_eqv (-(P.depth * fzHat)) (P.depth * fzHat))
            (QRat.add_neg_eqv (P.depth * fzHat))
        have h3 := QRat.eqv_trans h1
          (QRat.eqv_trans (QRat.add_congr h2 (QRat.eqv_refl _))
            (QRat.zero_add_eqv (P.twoMu * P.mMax)))
        exact QRat.eqv_trans h3 (QRat.mul_comm_eqv P.twoMu P.mMax)
      exact QRat.le_congr (QRat.eqv_refl _) hrhs hstep
    · rw [QRat.divPos_le_iff _ _ _ P.twoMu_pos]
      have hdiv_cancel : ((QRat.divPos (P.depth * fzHat - P.jamSlope * fxHat) P.twoMu P.twoMu_pos) *
          P.twoMu) ≈ℚ (P.depth * fzHat - P.jamSlope * fxHat) := by
        have hnat : (P.twoMu.num.natAbs : Int) = P.twoMu.num :=
          QRat.natAbs_eq_of_pos P.twoMu_pos
        let a := P.depth * fzHat - P.jamSlope * fxHat
        change ((a.num * (P.twoMu.den : Int)) * P.twoMu.num) * (a.den : Int) =
          a.num * (((a.den * P.twoMu.num.natAbs) * P.twoMu.den : Nat) : Int)
        simp only [Int.natCast_mul, hnat]
        ac_rfl
      have hLF_nonneg : QRat.zero ≤ P.depth * fzHat :=
        QRat.mul_nonneg (QRat.le_of_lt P.depth_pos) hfz
      have hneg_le : -(P.depth * fzHat) ≤ P.depth * fzHat :=
        QRat.le_trans (QRat.neg_nonpos_of_nonneg hLF_nonneg) hLF_nonneg
      have hsub_le : -(P.depth * fzHat) - P.jamSlope * fxHat ≤
          P.depth * fzHat - P.jamSlope * fxHat :=
        QRat.add_le_add_right hneg_le (-(P.jamSlope * fxHat))
      exact QRat.le_congr (QRat.eqv_refl _) (QRat.eqv_symm hdiv_cancel) hsub_le

theorem projectShield_axial_bounds (P : ShieldSpec) (u : Wrench) :
    P.fzMin ≤ (projectShield P u).fz ∧ (projectShield P u).fz ≤ P.fzMax := by
  unfold projectShield
  exact ⟨QRat.clamp_ge_lo P.fz_bounds_ordered u.fz, QRat.clamp_le_hi P.fz_bounds_ordered u.fz⟩

theorem projectShield_lateral_wrist_bound (P : ShieldSpec) (u : Wrench) :
    QRat.abs (projectShield P u).fx ≤ P.fxMax := by
  have hfz : QRat.zero ≤ QRat.clamp P.fzMin P.fzMax u.fz :=
    QRat.le_trans P.fzMin_nonneg (QRat.clamp_ge_lo P.fz_bounds_ordered u.fz)
  have hord : -(lateralBound P (QRat.clamp P.fzMin P.fzMax u.fz)) ≤
      lateralBound P (QRat.clamp P.fzMin P.fzMax u.fz) :=
    lateralBound_neg_le_self P hfz
  have habs : QRat.abs (projectShield P u).fx ≤
      lateralBound P (QRat.clamp P.fzMin P.fzMax u.fz) := by
    rw [QRat.abs_le_iff]
    unfold projectShield
    exact ⟨QRat.clamp_ge_lo hord u.fx, QRat.clamp_le_hi hord u.fx⟩
  exact QRat.le_trans habs (QRat.min_le_left _ _)

theorem projectShield_coulomb_cone (P : ShieldSpec) (u : Wrench) :
    P.mu * QRat.abs (projectShield P u).fx ≤ (projectShield P u).fz := by
  let fzHat := QRat.clamp P.fzMin P.fzMax u.fz
  have hfz : QRat.zero ≤ fzHat :=
    QRat.le_trans P.fzMin_nonneg (QRat.clamp_ge_lo P.fz_bounds_ordered u.fz)
  have hord : -(lateralBound P fzHat) ≤ lateralBound P fzHat :=
    lateralBound_neg_le_self P hfz
  have habs : QRat.abs (projectShield P u).fx ≤ lateralBound P fzHat := by
    rw [QRat.abs_le_iff]
    unfold projectShield
    exact ⟨QRat.clamp_ge_lo hord u.fx, QRat.clamp_le_hi hord u.fx⟩
  have hcone : lateralBound P fzHat ≤ QRat.divPos fzHat P.mu P.mu_pos := by
    unfold lateralBound
    exact QRat.le_trans (QRat.min_le_right _ _) (QRat.min_le_left _ _)
  have hdiv : QRat.abs (projectShield P u).fx ≤ QRat.divPos fzHat P.mu P.mu_pos :=
    QRat.le_trans habs hcone
  have hprod : QRat.abs (projectShield P u).fx * P.mu ≤ fzHat :=
    (QRat.le_divPos_iff _ _ _ P.mu_pos).mp hdiv
  exact QRat.le_congr (QRat.mul_comm_eqv _ P.mu) (QRat.eqv_refl _) hprod

theorem projectShield_moment_wrist_bound (P : ShieldSpec) (u : Wrench) :
    QRat.abs (projectShield P u).mTheta ≤ P.mMax := by
  let fzHat := QRat.clamp P.fzMin P.fzMax u.fz
  let bx := lateralBound P fzHat
  let fxHat := QRat.clamp (-bx) bx u.fx
  have hfz : QRat.zero ≤ fzHat :=
    QRat.le_trans P.fzMin_nonneg (QRat.clamp_ge_lo P.fz_bounds_ordered u.fz)
  have hbx : -bx ≤ bx := lateralBound_neg_le_self P hfz
  have hm_ord : momentLo P fxHat fzHat ≤ momentHi P fxHat fzHat :=
    momentBounds_ordered P hfz (QRat.clamp_ge_lo hbx u.fx) (QRat.clamp_le_hi hbx u.fx)
  rw [QRat.abs_le_iff]
  have hlo : -P.mMax ≤ (projectShield P u).mTheta :=
    QRat.le_trans (QRat.le_max_left _ _) (QRat.clamp_ge_lo hm_ord u.mTheta)
  have hhi : (projectShield P u).mTheta ≤ P.mMax :=
    QRat.le_trans (QRat.clamp_le_hi hm_ord u.mTheta) (QRat.min_le_left _ _)
  exact ⟨hlo, hhi⟩

theorem projectShield_whitney_no_jamming (P : ShieldSpec) (u : Wrench) :
    QRat.abs (P.twoMu * (projectShield P u).mTheta + P.jamSlope * (projectShield P u).fx) ≤
      P.depth * (projectShield P u).fz := by
  let fzHat := QRat.clamp P.fzMin P.fzMax u.fz
  let bx := lateralBound P fzHat
  let fxHat := QRat.clamp (-bx) bx u.fx
  let mHat := (projectShield P u).mTheta
  have hfz : QRat.zero ≤ fzHat :=
    QRat.le_trans P.fzMin_nonneg (QRat.clamp_ge_lo P.fz_bounds_ordered u.fz)
  have hbx : -bx ≤ bx := lateralBound_neg_le_self P hfz
  have hm_ord : momentLo P fxHat fzHat ≤ momentHi P fxHat fzHat :=
    momentBounds_ordered P hfz (QRat.clamp_ge_lo hbx u.fx) (QRat.clamp_le_hi hbx u.fx)
  rw [QRat.abs_le_iff]
  have hm_ge_jam :
      QRat.divPos (-(P.depth * fzHat) - P.jamSlope * fxHat) P.twoMu P.twoMu_pos ≤ mHat :=
    QRat.le_trans (QRat.le_max_right _ _) (QRat.clamp_ge_lo hm_ord u.mTheta)
  have hm_le_jam :
      mHat ≤ QRat.divPos (P.depth * fzHat - P.jamSlope * fxHat) P.twoMu P.twoMu_pos :=
    QRat.le_trans (QRat.clamp_le_hi hm_ord u.mTheta) (QRat.min_le_right _ _)
  have hlow1 : -(P.depth * fzHat) - P.jamSlope * fxHat ≤ mHat * P.twoMu :=
    (QRat.divPos_le_iff _ _ _ P.twoMu_pos).mp hm_ge_jam
  have hlow2 : -(P.depth * fzHat) - P.jamSlope * fxHat ≤ P.twoMu * mHat :=
    QRat.le_congr (QRat.eqv_refl _) (QRat.mul_comm_eqv mHat P.twoMu) hlow1
  have hlow3 : -(P.depth * fzHat) ≤ P.twoMu * mHat + P.jamSlope * fxHat :=
    (QRat.sub_le_iff_le_add _ _ _).mp hlow2
  have hhigh1 : mHat * P.twoMu ≤ P.depth * fzHat - P.jamSlope * fxHat :=
    (QRat.le_divPos_iff _ _ _ P.twoMu_pos).mp hm_le_jam
  have hhigh2 : P.twoMu * mHat ≤ P.depth * fzHat - P.jamSlope * fxHat :=
    QRat.le_congr (QRat.mul_comm_eqv mHat P.twoMu) (QRat.eqv_refl _) hhigh1
  have hhigh3 : P.twoMu * mHat + P.jamSlope * fxHat ≤ P.depth * fzHat :=
    (QRat.le_sub_iff_add_le _ _ _).mp hhigh2
  exact ⟨hlow3, hhigh3⟩

/-- Master Shield Soundness Theorem: `projectShield` always outputs a `SafeWrench`. -/
theorem projectShield_safe (P : ShieldSpec) (u : Wrench) :
    SafeWrench P (projectShield P u) :=
  ⟨projectShield_axial_bounds P u,
   projectShield_lateral_wrist_bound P u,
   projectShield_moment_wrist_bound P u,
   projectShield_coulomb_cone P u,
   projectShield_whitney_no_jamming P u⟩

/-- Residual RL Shield Soundness: any nominal + residual action is guaranteed safe. -/
theorem shieldResidual_safe (P : ShieldSpec) (uNom uRes : Wrench) :
    SafeWrench P (shieldResidual P uNom uRes) :=
  projectShield_safe P (Wrench.add uNom uRes)

/-- Exact Nominal Preservation: every already-safe wrench is syntactically fixed by `projectShield`. -/
theorem projectShield_preserves_safe (P : ShieldSpec) {u : Wrench} (hsafe : SafeWrench P u) :
    projectShield P u = u := by
  rcases hsafe with ⟨⟨hfz_lo, hfz_hi⟩, hfx_wrist, hm_wrist, hcone, hjam⟩
  have hfz_id : QRat.clamp P.fzMin P.fzMax u.fz = u.fz :=
    QRat.clamp_id_of_mem hfz_lo hfz_hi
  have hfx_abs_le_bx : QRat.abs u.fx ≤ lateralBound P u.fz := by
    unfold lateralBound
    rw [QRat.le_min_iff]
    refine ⟨hfx_wrist, ?_⟩
    rw [QRat.le_min_iff]
    refine ⟨?_, ?_⟩
    · rw [QRat.le_divPos_iff _ _ _ P.mu_pos]
      exact QRat.le_congr (QRat.mul_comm_eqv P.mu (QRat.abs u.fx)) (QRat.eqv_refl _) hcone
    · rw [QRat.le_divPos_iff _ _ _ P.jamSlope_pos]
      rw [QRat.abs_le_iff] at hjam hm_wrist
      have hm_scaled : QRat.abs (P.twoMu * u.mTheta) ≤ P.twoMu * P.mMax := by
        rw [QRat.abs_le_iff]
        have h2m_nonneg : QRat.zero ≤ P.twoMu := QRat.le_of_lt P.twoMu_pos
        have hhi : P.twoMu * u.mTheta ≤ P.twoMu * P.mMax :=
          QRat.mul_le_mul_of_nonneg_left h2m_nonneg hm_wrist.2
        have hlo1 : P.twoMu * (-P.mMax) ≤ P.twoMu * u.mTheta :=
          QRat.mul_le_mul_of_nonneg_left h2m_nonneg hm_wrist.1
        have hlo2 : -(P.twoMu * P.mMax) ≤ P.twoMu * u.mTheta :=
          QRat.le_congr (QRat.mul_neg_eqv P.twoMu P.mMax) (QRat.eqv_refl _) hlo1
        exact ⟨hlo2, hhi⟩
      rw [QRat.abs_le_iff] at hm_scaled
      have hpos_fx : u.fx * P.jamSlope ≤ P.depth * u.fz + P.twoMu * P.mMax := by
        have h1 : P.jamSlope * u.fx ≤ P.depth * u.fz - P.twoMu * u.mTheta := by
          have hcomm : P.jamSlope * u.fx + P.twoMu * u.mTheta ≤ P.depth * u.fz :=
            QRat.le_congr (QRat.add_comm_eqv (P.twoMu * u.mTheta) (P.jamSlope * u.fx))
              (QRat.eqv_refl _) hjam.2
          exact (QRat.le_sub_iff_add_le _ _ _).mpr hcomm
        have hneg_m : -(P.twoMu * u.mTheta) ≤ P.twoMu * P.mMax :=
          (QRat.neg_le_iff (P.twoMu * P.mMax) (P.twoMu * u.mTheta)).mp hm_scaled.1
        have h2 : P.depth * u.fz - P.twoMu * u.mTheta ≤ P.depth * u.fz + P.twoMu * P.mMax :=
          QRat.add_le_add_left (P.depth * u.fz) hneg_m
        exact QRat.le_congr (QRat.mul_comm_eqv P.jamSlope u.fx) (QRat.eqv_refl _)
          (QRat.le_trans h1 h2)
      have hneg_fx : (-u.fx) * P.jamSlope ≤ P.depth * u.fz + P.twoMu * P.mMax := by
        have h1 : -(P.depth * u.fz) - P.twoMu * u.mTheta ≤ P.jamSlope * u.fx := by
          have hcomm : -(P.depth * u.fz) ≤ P.jamSlope * u.fx + P.twoMu * u.mTheta :=
            QRat.le_congr (QRat.eqv_refl _)
              (QRat.add_comm_eqv (P.twoMu * u.mTheta) (P.jamSlope * u.fx)) hjam.1
          exact (QRat.sub_le_iff_le_add _ _ _).mpr hcomm
        have h2 : -(P.jamSlope * u.fx) ≤ P.depth * u.fz + P.twoMu * u.mTheta := by
          have hneg1 : -(P.jamSlope * u.fx) ≤ -(-(P.depth * u.fz) - P.twoMu * u.mTheta) :=
            (QRat.neg_le_neg_iff _ _).mpr h1
          have hrew : (-(-(P.depth * u.fz) - P.twoMu * u.mTheta)) ≈ℚ
              (P.depth * u.fz + P.twoMu * u.mTheta) := by
            let A := P.depth * u.fz
            let B := P.twoMu * u.mTheta
            change (-((-A.num) * (B.den : Int) + (-B.num) * (A.den : Int))) *
                ((A.den * B.den : Nat) : Int) =
              (A.num * (B.den : Int) + B.num * (A.den : Int)) *
                ((A.den * B.den : Nat) : Int)
            simp only [Int.neg_add, Int.neg_mul, Int.neg_neg]
          exact QRat.le_congr (QRat.eqv_refl _) hrew hneg1
        have h3 : P.depth * u.fz + P.twoMu * u.mTheta ≤ P.depth * u.fz + P.twoMu * P.mMax :=
          QRat.add_le_add_left (P.depth * u.fz) hm_scaled.2
        have hmul_eqv : (-(P.jamSlope * u.fx)) ≈ℚ ((-u.fx) * P.jamSlope) :=
          QRat.eqv_symm (QRat.eqv_trans (QRat.neg_mul_eqv u.fx P.jamSlope)
            (QRat.neg_congr (QRat.mul_comm_eqv u.fx P.jamSlope)))
        exact QRat.le_congr hmul_eqv (QRat.eqv_refl _) (QRat.le_trans h2 h3)
      have habs_mul : (QRat.abs u.fx * P.jamSlope) ≤ P.depth * u.fz + P.twoMu * P.mMax := by
        unfold QRat.abs
        if hlt : u.fx < QRat.zero then
          simp only [hlt, ↓reduceIte]
          exact hneg_fx
        else
          simp only [hlt, ↓reduceIte]
          exact hpos_fx
      exact habs_mul
  have hfx_bounds := (QRat.abs_le_iff u.fx (lateralBound P u.fz)).mp hfx_abs_le_bx
  have hfx_id : QRat.clamp (-(lateralBound P u.fz)) (lateralBound P u.fz) u.fx = u.fx :=
    QRat.clamp_id_of_mem hfx_bounds.1 hfx_bounds.2
  have hm_lo_le : momentLo P u.fx u.fz ≤ u.mTheta := by
    unfold momentLo
    rw [QRat.max_le_iff]
    refine ⟨((QRat.abs_le_iff u.mTheta P.mMax).mp hm_wrist).1, ?_⟩
    rw [QRat.divPos_le_iff _ _ _ P.twoMu_pos]
    have hjam_bounds := (QRat.abs_le_iff _ _).mp hjam
    have hsub : -(P.depth * u.fz) - P.jamSlope * u.fx ≤ P.twoMu * u.mTheta :=
      (QRat.sub_le_iff_le_add _ _ _).mpr hjam_bounds.1
    exact QRat.le_congr (QRat.eqv_refl _) (QRat.mul_comm_eqv P.twoMu u.mTheta) hsub
  have hm_le_hi : u.mTheta ≤ momentHi P u.fx u.fz := by
    unfold momentHi
    rw [QRat.le_min_iff]
    refine ⟨((QRat.abs_le_iff u.mTheta P.mMax).mp hm_wrist).2, ?_⟩
    rw [QRat.le_divPos_iff _ _ _ P.twoMu_pos]
    have hjam_bounds := (QRat.abs_le_iff _ _).mp hjam
    have hsub : P.twoMu * u.mTheta ≤ P.depth * u.fz - P.jamSlope * u.fx :=
      (QRat.le_sub_iff_add_le _ _ _).mpr hjam_bounds.2
    exact QRat.le_congr (QRat.mul_comm_eqv P.twoMu u.mTheta) (QRat.eqv_refl _) hsub
  have hm_id : QRat.clamp (momentLo P u.fx u.fz) (momentHi P u.fx u.fz) u.mTheta = u.mTheta :=
    QRat.clamp_id_of_mem hm_lo_le hm_le_hi
  cases u with
  | mk fx fz mTheta =>
    unfold projectShield
    dsimp only [] at hfz_id hfx_id hm_id ⊢
    rw [hfz_id, hfx_id, hm_id]

/-- Exact Idempotence: applying `projectShield` twice equals applying it once. -/
theorem projectShield_idempotent (P : ShieldSpec) (u : Wrench) :
    projectShield P (projectShield P u) = projectShield P u :=
  projectShield_preserves_safe P (projectShield_safe P u)

/-- Zero residual action preserves any safe nominal CAD policy up to rational equivalence. -/
theorem shieldResidual_zero_preserves_nominal (P : ShieldSpec) {uNom : Wrench}
    (hsafe : SafeWrench P uNom) :
    Wrench.Eqv (shieldResidual P uNom Wrench.zero) uNom := by
  let uSum := Wrench.add uNom Wrench.zero
  have heqv_fx : uSum.fx ≈ℚ uNom.fx := QRat.add_zero_eqv uNom.fx
  have heqv_fz : uSum.fz ≈ℚ uNom.fz := QRat.add_zero_eqv uNom.fz
  have heqv_m : uSum.mTheta ≈ℚ uNom.mTheta := QRat.add_zero_eqv uNom.mTheta
  have hsafe_sum : SafeWrench P uSum := by
    rcases hsafe with ⟨⟨hfz1, hfz2⟩, hfx, hm, hcone, hjam⟩
    refine ⟨⟨?_, ?_⟩, ?_, ?_, ?_, ?_⟩
    · exact QRat.le_congr (QRat.eqv_refl _) (QRat.eqv_symm heqv_fz) hfz1
    · exact QRat.le_congr (QRat.eqv_symm heqv_fz) (QRat.eqv_refl _) hfz2
    · exact QRat.le_congr (QRat.abs_congr (QRat.eqv_symm heqv_fx)) (QRat.eqv_refl _) hfx
    · exact QRat.le_congr (QRat.abs_congr (QRat.eqv_symm heqv_m)) (QRat.eqv_refl _) hm
    · exact QRat.le_congr
        (QRat.mul_congr (QRat.eqv_refl _) (QRat.abs_congr (QRat.eqv_symm heqv_fx)))
        (QRat.eqv_symm heqv_fz) hcone
    · have hlin : (P.twoMu * uNom.mTheta + P.jamSlope * uNom.fx) ≈ℚ
          (P.twoMu * uSum.mTheta + P.jamSlope * uSum.fx) :=
        QRat.add_congr
          (QRat.mul_congr (QRat.eqv_refl _) (QRat.eqv_symm heqv_m))
          (QRat.mul_congr (QRat.eqv_refl _) (QRat.eqv_symm heqv_fx))
      exact QRat.le_congr (QRat.abs_congr hlin)
        (QRat.mul_congr (QRat.eqv_refl _) (QRat.eqv_symm heqv_fz)) hjam
  have hid : shieldResidual P uNom Wrench.zero = uSum :=
    projectShield_preserves_safe P hsafe_sum
  rw [hid]
  exact ⟨heqv_fx, heqv_fz, heqv_m⟩

/-- Axial shield component is 1-Lipschitz non-expansive across arbitrary wrenches. -/
theorem projectShield_axial_nonexpansive (P : ShieldSpec) (u v : Wrench) :
    QRat.abs ((projectShield P u).fz - (projectShield P v).fz) ≤ QRat.abs (u.fz - v.fz) :=
  QRat.clamp_nonexpansive P.fz_bounds_ordered u.fz v.fz

/-- Axial residual deviation from a safe nominal wrench is bounded by `|uRes.fz|`. -/
theorem shieldResidual_axial_deviation_bound (P : ShieldSpec) {uNom : Wrench} (uRes : Wrench)
    (hsafe : SafeWrench P uNom) :
    QRat.abs ((shieldResidual P uNom uRes).fz - uNom.fz) ≤ QRat.abs uRes.fz :=
  QRat.clamp_deviation_le_residual hsafe.1.1 hsafe.1.2

/-- When axial force is unperturbed (`uRes.fz = 0`), lateral residual deviation is bounded by `|uRes.fx|`. -/
theorem shieldResidual_lateral_deviation_bound_fixed_fz (P : ShieldSpec) {uNom : Wrench}
    (uRes : Wrench) (hsafe : SafeWrench P uNom) (hfz_eq : (Wrench.add uNom uRes).fz = uNom.fz) :
    QRat.abs ((shieldResidual P uNom uRes).fx - uNom.fx) ≤ QRat.abs uRes.fx := by
  have hid_nom : projectShield P uNom = uNom := projectShield_preserves_safe P hsafe
  have hfz_hat_sum : QRat.clamp P.fzMin P.fzMax (Wrench.add uNom uRes).fz = uNom.fz := by
    rw [hfz_eq]
    exact QRat.clamp_id_of_mem hsafe.1.1 hsafe.1.2
  have hfx_nom_lo : -(lateralBound P uNom.fz) ≤ uNom.fx := by
    have hfz_nom : QRat.clamp P.fzMin P.fzMax uNom.fz = uNom.fz :=
      QRat.clamp_id_of_mem hsafe.1.1 hsafe.1.2
    have hord : -(lateralBound P uNom.fz) ≤ lateralBound P uNom.fz :=
      lateralBound_neg_le_self P (QRat.le_trans P.fzMin_nonneg hsafe.1.1)
    have hclamp_ge := QRat.clamp_ge_lo hord uNom.fx
    have heq_fx : (projectShield P uNom).fx = uNom.fx := congrArg Wrench.fx hid_nom
    unfold projectShield at heq_fx
    dsimp only [] at heq_fx
    rw [hfz_nom] at heq_fx
    rw [← heq_fx]
    exact hclamp_ge
  have hfx_nom_hi : uNom.fx ≤ lateralBound P uNom.fz := by
    have hfz_nom : QRat.clamp P.fzMin P.fzMax uNom.fz = uNom.fz :=
      QRat.clamp_id_of_mem hsafe.1.1 hsafe.1.2
    have hord : -(lateralBound P uNom.fz) ≤ lateralBound P uNom.fz :=
      lateralBound_neg_le_self P (QRat.le_trans P.fzMin_nonneg hsafe.1.1)
    have hclamp_le := QRat.clamp_le_hi hord uNom.fx
    have heq_fx : (projectShield P uNom).fx = uNom.fx := congrArg Wrench.fx hid_nom
    unfold projectShield at heq_fx
    dsimp only [] at heq_fx
    rw [hfz_nom] at heq_fx
    rw [← heq_fx]
    exact hclamp_le
  have hres_fx : (shieldResidual P uNom uRes).fx =
      QRat.clamp (-(lateralBound P uNom.fz)) (lateralBound P uNom.fz) (uNom.fx + uRes.fx) := by
    unfold shieldResidual projectShield
    dsimp only []
    rw [hfz_hat_sum]
    rfl
  rw [hres_fx]
  exact QRat.clamp_deviation_le_residual hfx_nom_lo hfx_nom_hi

/-
## Mutant Shield Refutations

We formalize two plausible defective action-clipping mutants often implemented in
robotic RL pipelines and prove constructively that both violate `SafeWrench` on
concrete tight-clearance peg-insertion configurations:
1. `naiveBoxClamp`: clamps `|F_x| <= F_x_max`, `F_z in [F_z_min, F_z_max]`, `|M_theta| <= M_max`
   independently without friction-cone coupling.
2. `decoupledConeClamp`: enforces all box limits AND `mu * |F_x| <= F_z`, yet omits
   Whitney's coupled `(F_x, M_theta)` jamming boundary.
-/

def naiveBoxClamp (P : ShieldSpec) (u : Wrench) : Wrench :=
  ⟨QRat.clamp (-P.fxMax) P.fxMax u.fx,
   QRat.clamp P.fzMin P.fzMax u.fz,
   QRat.clamp (-P.mMax) P.mMax u.mTheta⟩

def decoupledConeClamp (P : ShieldSpec) (u : Wrench) : Wrench :=
  let fzHat := QRat.clamp P.fzMin P.fzMax u.fz
  let bx := QRat.min P.fxMax (QRat.divPos fzHat P.mu P.mu_pos)
  ⟨QRat.clamp (-bx) bx u.fx,
   fzHat,
   QRat.clamp (-P.mMax) P.mMax u.mTheta⟩

/-- Benchmark tight-clearance CAD spec (`mu = 0.40`, `R = 5 mm`, `L = 10 mm > 4 mm`). -/
def benchmarkSpec : ShieldSpec where
  mu := qmk 2 5
  radius := qmk 5 1000
  depth := qmk 10 1000
  fzMin := qmk 4 1
  fzMax := qmk 25 1
  fxMax := qmk 12 1
  mMax := qmk 200 1000
  mu_pos := by decide
  radius_pos := by decide
  wedge_free_depth := by decide
  fzMin_nonneg := by decide
  fz_bounds_ordered := by decide
  fxMax_nonneg := by decide
  mMax_nonneg := by decide

/-- Mutant Refutation 1: `naiveBoxClamp` violates the Coulomb cone while `projectShield` is safe. -/
theorem naiveBoxClamp_violates_safeWrench :
    ∃ u : Wrench,
      ¬ SafeWrench benchmarkSpec (naiveBoxClamp benchmarkSpec u) ∧
      SafeWrench benchmarkSpec (projectShield benchmarkSpec u) := by
  let uBad : Wrench := ⟨qmk 20 1, qmk 4 1, qmk 0 1⟩
  refine ⟨uBad, ?_, projectShield_safe benchmarkSpec uBad⟩
  intro hsafe
  have hcone : benchmarkSpec.mu * QRat.abs (naiveBoxClamp benchmarkSpec uBad).fx ≤
      (naiveBoxClamp benchmarkSpec uBad).fz := hsafe.2.2.2.1
  revert hcone
  decide

/--
Mutant Refutation 2: `decoupledConeClamp` satisfies every box bound and the
Coulomb lateral cone `mu * |F_x| <= F_z`, yet violates Whitney's two-point
no-jamming inequality while `projectShield` restores full safety.
-/
theorem decoupledConeClamp_violates_whitney_jamming :
    ∃ u : Wrench,
      (benchmarkSpec.mu * QRat.abs (decoupledConeClamp benchmarkSpec u).fx ≤
        (decoupledConeClamp benchmarkSpec u).fz) ∧
      ¬ SafeWrench benchmarkSpec (decoupledConeClamp benchmarkSpec u) ∧
      SafeWrench benchmarkSpec (projectShield benchmarkSpec u) := by
  let uJam : Wrench := ⟨qmk 12 1, qmk 4 1, qmk 180 1000⟩
  refine ⟨uJam, ?_, ?_, projectShield_safe benchmarkSpec uJam⟩
  · decide
  · intro hsafe
    have hjam := hsafe.2.2.2.2
    revert hjam
    decide

end CadPegSafety
