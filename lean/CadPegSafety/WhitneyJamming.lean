import CadPegSafety.Rational

/-
# Whitney (1982) Two-Point Peg-in-Hole Wedging and Jamming Mechanics

Constructive formalization of quasi-static two-point contact equilibrium during
tight-clearance cylindrical peg insertion:
1. Self-locking two-point wedging impossibility when insertion depth exceeds the
   critical friction-diameter cone `2 * R * mu < L` (`L / (2 * R * mu) > 1`),
   paired with a sharp constructive wedging witness when `0 < L <= 2 * R * mu`.
2. Angular wedging-free clearance corridor `mu * R * |theta| < R_hole - R`
   guaranteeing `2 * R * mu < L` at two-point contact onset `L * |theta| = 2 * (R_hole - R)`.
3. Exact derivation of Whitney's two-point no-jamming wrench inequality
   `mu * (2 * M_theta + (L + 2 * mu * R) * F_x) <= L * F_z` from two-contact
   normal and Coulomb sliding equilibrium.
-/

namespace CadPegSafety

/-- Cylindrical CAD peg-and-hole geometry with positive Coulomb friction `mu`. -/
structure PegGeometry where
  radius : QRat
  holeRadius : QRat
  mu : QRat
  radius_pos : QRat.zero < radius
  clearance_pos : radius < holeRadius
  mu_pos : QRat.zero < mu

namespace PegGeometry

/-- Radial clearance gap `delta = R_hole - R > 0`. -/
def clearanceGap (G : PegGeometry) : QRat :=
  G.holeRadius - G.radius

theorem clearanceGap_pos (G : PegGeometry) : QRat.zero < G.clearanceGap := by
  unfold clearanceGap
  rw [QRat.zero_lt_iff]
  have hlt := G.clearance_pos
  change G.radius.num * (G.holeRadius.den : Int) < G.holeRadius.num * (G.radius.den : Int) at hlt
  change 0 < G.holeRadius.num * (G.radius.den : Int) + (-G.radius.num) * (G.holeRadius.den : Int)
  simp only [Int.neg_mul]
  omega

/-- Critical wedging depth `L_wedge = 2 * R * mu`. -/
def criticalWedgeDepth (G : PegGeometry) : QRat :=
  QRat.two * G.radius * G.mu

theorem criticalWedgeDepth_pos (G : PegGeometry) : QRat.zero < G.criticalWedgeDepth :=
  QRat.mul_pos (QRat.mul_pos QRat.two_pos G.radius_pos) G.mu_pos

end PegGeometry

/--
Opposing two-point contact reaction pair at tip `(+R, 0)` and hole mouth `(-R, L)`
in static self-locking equilibrium under zero external driving wrench.
-/
structure SelfLockingTwoPointState (G : PegGeometry) (depth : QRat) where
  f1 : QRat
  f2 : QRat
  t1 : QRat
  t2 : QRat
  f1_nonneg : QRat.zero ≤ f1
  f2_nonneg : QRat.zero ≤ f2
  coulomb1 : QRat.abs t1 ≤ G.mu * f1
  coulomb2 : QRat.abs t2 ≤ G.mu * f2
  lateral_eq : f1 ≈ℚ f2
  axial_eq : t1 + t2 ≈ℚ QRat.zero
  moment_eq : QRat.two * G.radius * t1 ≈ℚ depth * f1

/--
Whitney Wedging Impossibility Theorem:
When insertion depth exceeds the critical cone `2 * R * mu < L` (equivalent to
dimensionless ratio `L / (2 * R * mu) > 1`), no self-locking two-point contact
state with positive normal compression `0 < f1` can exist.
-/
theorem no_self_locking_wedge_above_critical_depth
    (G : PegGeometry) (depth : QRat)
    (hdepth : G.criticalWedgeDepth < depth)
    (S : SelfLockingTwoPointState G depth) :
    ¬ (QRat.zero < S.f1) := by
  intro hf1_pos
  have ht1_le : S.t1 ≤ G.mu * S.f1 :=
    QRat.le_trans (QRat.le_abs_self S.t1) S.coulomb1
  have h2R_pos : QRat.zero < QRat.two * G.radius :=
    QRat.mul_pos QRat.two_pos G.radius_pos
  have h2R_nonneg : QRat.zero ≤ QRat.two * G.radius :=
    QRat.le_of_lt h2R_pos
  have hmom_le : (QRat.two * G.radius) * S.t1 ≤ (QRat.two * G.radius) * (G.mu * S.f1) :=
    QRat.mul_le_mul_of_nonneg_left h2R_nonneg ht1_le
  have hrhs_eqv : ((QRat.two * G.radius) * (G.mu * S.f1)) ≈ℚ (G.criticalWedgeDepth * S.f1) := by
    unfold PegGeometry.criticalWedgeDepth
    exact QRat.eqv_symm (QRat.mul_assoc_eqv (QRat.two * G.radius) G.mu S.f1)
  have hdepth_le : depth * S.f1 ≤ G.criticalWedgeDepth * S.f1 :=
    QRat.le_congr S.moment_eq hrhs_eqv hmom_le
  have hcancel : depth ≤ G.criticalWedgeDepth := by
    have hcomm1 : S.f1 * depth ≤ S.f1 * G.criticalWedgeDepth :=
      QRat.le_congr (QRat.mul_comm_eqv depth S.f1)
        (QRat.mul_comm_eqv G.criticalWedgeDepth S.f1) hdepth_le
    exact QRat.le_of_mul_le_mul_left hf1_pos hcomm1
  have hnot : ¬ (G.criticalWedgeDepth < depth) :=
    (QRat.not_lt_iff_le G.criticalWedgeDepth depth).mpr hcancel
  exact hnot hdepth

/--
Sharpness of Whitney's Wedging Boundary:
Whenever `0 <= L <= 2 * R * mu`, any positive normal compression `0 < f` admits
an explicit constructive self-locking two-point contact equilibrium satisfying
all Coulomb friction-cone and static force-moment balance equations.
-/
theorem self_locking_wedge_witness_at_or_below_critical_depth
    (G : PegGeometry) (depth f : QRat)
    (hdepth_nonneg : QRat.zero ≤ depth)
    (hdepth_le : depth ≤ G.criticalWedgeDepth)
    (hf_pos : QRat.zero < f) :
    ∃ S : SelfLockingTwoPointState G depth, QRat.zero < S.f1 := by
  have h2R_pos : QRat.zero < QRat.two * G.radius :=
    QRat.mul_pos QRat.two_pos G.radius_pos
  let t1 : QRat := QRat.divPos (depth * f) (QRat.two * G.radius) h2R_pos
  have hf_nonneg : QRat.zero ≤ f := QRat.le_of_lt hf_pos
  have ht1_nonneg : QRat.zero ≤ t1 :=
    QRat.divPos_nonneg (QRat.mul_nonneg hdepth_nonneg hf_nonneg) h2R_pos
  have ht1_le : t1 ≤ G.mu * f := by
    apply (QRat.divPos_le_iff (depth * f) (QRat.two * G.radius) (G.mu * f) h2R_pos).mpr
    have hmul : depth * f ≤ G.criticalWedgeDepth * f :=
      QRat.mul_le_mul_of_nonneg_right hdepth_le hf_nonneg
    have hrew : (G.criticalWedgeDepth * f) ≈ℚ ((G.mu * f) * (QRat.two * G.radius)) := by
      unfold PegGeometry.criticalWedgeDepth
      change (((2 * G.radius.num) * G.mu.num) * f.num) *
          (((G.mu.den * f.den) * (1 * G.radius.den) : Nat) : Int) =
        ((G.mu.num * f.num) * (2 * G.radius.num)) *
          ((((1 * G.radius.den) * G.mu.den) * f.den : Nat) : Int)
      simp only [Int.natCast_mul, Int.natCast_one]
      ac_rfl
    exact QRat.le_congr (QRat.eqv_refl _) hrew hmul
  have hc1 : QRat.abs t1 ≤ G.mu * f := by
    rw [QRat.abs_le_iff]
    have hmu_f_nonneg : QRat.zero ≤ G.mu * f :=
      QRat.mul_nonneg (QRat.le_of_lt G.mu_pos) hf_nonneg
    have hneg_le_zero : -(G.mu * f) ≤ QRat.zero :=
      QRat.neg_nonpos_of_nonneg hmu_f_nonneg
    exact ⟨QRat.le_trans hneg_le_zero ht1_nonneg, ht1_le⟩
  have hc2 : QRat.abs (-t1) ≤ G.mu * f :=
    QRat.le_congr (QRat.eqv_symm (QRat.abs_neg_eqv t1)) (QRat.eqv_refl _) hc1
  have hmom : (QRat.two * G.radius) * t1 ≈ℚ depth * f := by
    change ((2 * G.radius.num) * ((depth.num * f.num) * ((1 * G.radius.den : Nat) : Int))) *
        ((depth.den * f.den : Nat) : Int) =
      (depth.num * f.num) *
        (((1 * G.radius.den) * ((depth.den * f.den) * (2 * G.radius.num).natAbs) : Nat) : Int)
    have hnat : ((2 * G.radius.num).natAbs : Int) = 2 * G.radius.num :=
      QRat.natAbs_eq_of_pos h2R_pos
    simp only [Int.natCast_mul, Int.natCast_one, hnat]
    ac_rfl
  exact ⟨{
    f1 := f
    f2 := f
    t1 := t1
    t2 := -t1
    f1_nonneg := hf_nonneg
    f2_nonneg := hf_nonneg
    coulomb1 := hc1
    coulomb2 := hc2
    lateral_eq := QRat.eqv_refl f
    axial_eq := QRat.add_neg_eqv t1
    moment_eq := hmom
  }, hf_pos⟩

/--
Angular Wedging-Free Corridor Theorem:
If peg tilt magnitude `0 < thetaAbs` satisfies Whitney's angular clearance bound
`mu * R * thetaAbs < R_hole - R`, then at two-point contact onset
`depth * thetaAbs ≈ 2 * (R_hole - R)`, insertion depth strictly exceeds the
critical wedging cone: `2 * R * mu < depth`.
-/
theorem wedging_free_angle_corridor_implies_depth_above_cone
    (G : PegGeometry) (thetaAbs depth : QRat)
    (htheta_pos : QRat.zero < thetaAbs)
    (hang : G.mu * G.radius * thetaAbs < G.clearanceGap)
    (honset : depth * thetaAbs ≈ℚ QRat.two * G.clearanceGap) :
    G.criticalWedgeDepth < depth := by
  have hscaled : QRat.two * (G.mu * G.radius * thetaAbs) < QRat.two * G.clearanceGap := by
    if hlt : QRat.two * (G.mu * G.radius * thetaAbs) < QRat.two * G.clearanceGap then
      exact hlt
    else
      have hge : QRat.two * G.clearanceGap ≤ QRat.two * (G.mu * G.radius * thetaAbs) :=
        (QRat.not_lt_iff_le _ _).mp hlt
      have hge' : G.clearanceGap ≤ G.mu * G.radius * thetaAbs :=
        QRat.le_of_mul_le_mul_left QRat.two_pos hge
      exact absurd hang ((QRat.not_lt_iff_le _ _).mpr hge')
  have hlhs_eqv : (QRat.two * (G.mu * G.radius * thetaAbs)) ≈ℚ
      (G.criticalWedgeDepth * thetaAbs) := by
    unfold PegGeometry.criticalWedgeDepth
    change (2 * ((G.mu.num * G.radius.num) * thetaAbs.num)) *
        ((((1 * G.radius.den) * G.mu.den) * thetaAbs.den : Nat) : Int) =
      (((2 * G.radius.num) * G.mu.num) * thetaAbs.num) *
        ((1 * ((G.mu.den * G.radius.den) * thetaAbs.den) : Nat) : Int)
    simp only [Int.natCast_mul, Int.natCast_one]
    ac_rfl
  have hcmp : G.criticalWedgeDepth * thetaAbs < depth * thetaAbs :=
    QRat.lt_congr hlhs_eqv (QRat.eqv_symm honset) hscaled
  if hres : G.criticalWedgeDepth < depth then
    exact hres
  else
    have hge : depth ≤ G.criticalWedgeDepth := (QRat.not_lt_iff_le _ _).mp hres
    have hmul : depth * thetaAbs ≤ G.criticalWedgeDepth * thetaAbs :=
      QRat.mul_le_mul_of_nonneg_right hge (QRat.le_of_lt htheta_pos)
    exact absurd hcmp ((QRat.not_lt_iff_le _ _).mpr hmul)

private theorem two_mul_eqv (b : QRat) : QRat.two * b ≈ℚ b + b := by
  change (2 * b.num) * ((b.den * b.den : Nat) : Int) =
    (b.num * (b.den : Int) + b.num * (b.den : Int)) * ((1 * b.den : Nat) : Int)
  simp only [Int.natCast_mul, Int.natCast_one, Int.add_mul, Int.one_mul]
  have h1 : (2 * b.num) * ((b.den : Int) * (b.den : Int)) =
      2 * (b.num * (b.den : Int) * (b.den : Int)) := by ac_rfl
  rw [h1]
  omega

private theorem sub_add_add_cancel_eqv (x y z : QRat) : (x - y) + (z + y) ≈ℚ x + z := by
  have h1 : (z + y) ≈ℚ (y + z) := QRat.add_comm_eqv z y
  have h2 : ((x - y) + (z + y)) ≈ℚ ((x - y) + (y + z)) :=
    QRat.add_congr (QRat.eqv_refl _) h1
  have h3 : ((x - y) + (y + z)) ≈ℚ (((x - y) + y) + z) :=
    QRat.eqv_symm (QRat.add_assoc_eqv (x - y) y z)
  have h4 : (((x - y) + y) + z) ≈ℚ (x + z) :=
    QRat.add_congr (QRat.sub_add_cancel_eqv x y) (QRat.eqv_refl z)
  exact QRat.eqv_trans h2 (QRat.eqv_trans h3 h4)

/--
Active Two-Point Sliding Wrench Identity (Whitney 1982, Eq. 17):
When contact normals `f1, f2` balance applied lateral force `F_x = f1 - f2`
and tip moment `M_theta = L * f2 - mu * R * F_x`, the depth-scaled normal load
satisfies `L * (f1 + f2) ≈ 2 * M_theta + (L + 2 * mu * R) * F_x`.
-/
theorem two_point_sliding_wrench_identity
    (G : PegGeometry) (depth f1 f2 fx mTheta : QRat)
    (hfx : fx ≈ℚ f1 - f2)
    (hm : mTheta ≈ℚ depth * f2 - G.mu * G.radius * fx) :
    depth * (f1 + f2) ≈ℚ
      QRat.two * mTheta + (depth + QRat.two * G.mu * G.radius) * fx := by
  let d := f1 - f2
  have hfx_rhs : (depth + QRat.two * G.mu * G.radius) * fx ≈ℚ
      (depth + QRat.two * G.mu * G.radius) * d :=
    QRat.mul_congr (QRat.eqv_refl _) hfx
  have hm_sub : depth * f2 - G.mu * G.radius * fx ≈ℚ
      depth * f2 - G.mu * G.radius * d :=
    QRat.sub_congr (QRat.eqv_refl _) (QRat.mul_congr (QRat.eqv_refl _) hfx)
  have hm_eqv : QRat.two * mTheta ≈ℚ
      QRat.two * (depth * f2 - G.mu * G.radius * d) :=
    QRat.mul_congr (QRat.eqv_refl _) (QRat.eqv_trans hm hm_sub)
  have hsum : (QRat.two * mTheta + (depth + QRat.two * G.mu * G.radius) * fx) ≈ℚ
      (QRat.two * (depth * f2 - G.mu * G.radius * d) +
        (depth + QRat.two * G.mu * G.radius) * d) :=
    QRat.add_congr hm_eqv hfx_rhs
  let A := depth * f2
  let B := G.mu * G.radius * d
  have h2AB : (QRat.two * (A - B)) ≈ℚ (QRat.two * A - QRat.two * B) := by
    have hd1 := QRat.left_distrib_eqv QRat.two A (-B)
    have hn1 := QRat.mul_neg_eqv QRat.two B
    exact QRat.eqv_trans hd1 (QRat.add_congr (QRat.eqv_refl _) hn1)
  have h2B_assoc : ((QRat.two * G.mu * G.radius) * d) ≈ℚ (QRat.two * B) := by
    unfold B
    change (((2 * G.mu.num) * G.radius.num) * d.num) *
        ((1 * ((G.mu.den * G.radius.den) * d.den) : Nat) : Int) =
      (2 * ((G.mu.num * G.radius.num) * d.num)) *
        ((((1 * G.mu.den) * G.radius.den) * d.den : Nat) : Int)
    simp only [Int.natCast_mul, Int.natCast_one]
    ac_rfl
  have hRight : ((depth + QRat.two * G.mu * G.radius) * d) ≈ℚ (depth * d + QRat.two * B) :=
    QRat.eqv_trans (QRat.right_distrib_eqv depth (QRat.two * G.mu * G.radius) d)
      (QRat.add_congr (QRat.eqv_refl _) h2B_assoc)
  have hCancelB : (QRat.two * (A - B) + (depth + QRat.two * G.mu * G.radius) * d) ≈ℚ
      (QRat.two * A + depth * d) :=
    QRat.eqv_trans (QRat.add_congr h2AB hRight)
      (sub_add_add_cancel_eqv (QRat.two * A) (QRat.two * B) (depth * d))
  have h2A : (QRat.two * A) ≈ℚ (depth * (QRat.two * f2)) := by
    unfold A
    change (2 * (depth.num * f2.num)) * ((depth.den * (1 * f2.den) : Nat) : Int) =
      (depth.num * (2 * f2.num)) * ((1 * (depth.den * f2.den) : Nat) : Int)
    simp only [Int.natCast_mul, Int.natCast_one]
    ac_rfl
  have hFactorL : (QRat.two * A + depth * d) ≈ℚ (depth * (QRat.two * f2 + d)) :=
    QRat.eqv_trans (QRat.add_congr h2A (QRat.eqv_refl _))
      (QRat.eqv_symm (QRat.left_distrib_eqv depth (QRat.two * f2) d))
  have hf_sum : (QRat.two * f2 + d) ≈ℚ (f1 + f2) := by
    unfold d
    have hstep1 : (QRat.two * f2 + (f1 - f2)) ≈ℚ ((f2 + f2) + (f1 - f2)) :=
      QRat.add_congr (two_mul_eqv f2) (QRat.eqv_refl _)
    have hstep2 : ((f2 + f2) + (f1 - f2)) ≈ℚ (f2 + (f2 + (f1 - f2))) :=
      QRat.add_assoc_eqv f2 f2 (f1 - f2)
    have hstep3 : (f2 + (f1 - f2)) ≈ℚ f1 :=
      QRat.eqv_trans (QRat.add_comm_eqv f2 (f1 - f2)) (QRat.sub_add_cancel_eqv f1 f2)
    have hstep4 : (f2 + (f2 + (f1 - f2))) ≈ℚ (f1 + f2) :=
      QRat.eqv_trans (QRat.add_congr (QRat.eqv_refl f2) hstep3) (QRat.add_comm_eqv f2 f1)
    exact QRat.eqv_trans hstep1 (QRat.eqv_trans hstep2 hstep4)
  have hpoly : (depth * (f1 + f2)) ≈ℚ
      (QRat.two * (A - B) + (depth + QRat.two * G.mu * G.radius) * d) :=
    QRat.eqv_symm (QRat.eqv_trans hCancelB
      (QRat.eqv_trans hFactorL (QRat.mul_congr (QRat.eqv_refl depth) hf_sum)))
  exact QRat.eqv_trans hpoly (QRat.eqv_symm hsum)

/--
Whitney Two-Point No-Jamming Equivalence Theorem (Whitney 1982, Eq. 18):
At positive engagement depth `0 < L`, applied axial force `F_z` overcomes total
two-point Coulomb sliding friction `mu * (f1 + f2) <= F_z` if and only if
`mu * (2 * M_theta + (L + 2 * mu * R) * F_x) <= L * F_z`.
-/
theorem whitney_no_jamming_iff_axial_overcomes_friction
    (G : PegGeometry) (depth f1 f2 fx fz mTheta : QRat)
    (hdepth_pos : QRat.zero < depth)
    (hfx : fx ≈ℚ f1 - f2)
    (hm : mTheta ≈ℚ depth * f2 - G.mu * G.radius * fx) :
    G.mu * (f1 + f2) ≤ fz ↔
      G.mu * (QRat.two * mTheta + (depth + QRat.two * G.mu * G.radius) * fx) ≤ depth * fz := by
  have hid := two_point_sliding_wrench_identity G depth f1 f2 fx mTheta hfx hm
  have hmul_id : (depth * (G.mu * (f1 + f2))) ≈ℚ
      (G.mu * (QRat.two * mTheta + (depth + QRat.two * G.mu * G.radius) * fx)) := by
    have hswap : (depth * (G.mu * (f1 + f2))) ≈ℚ (G.mu * (depth * (f1 + f2))) := by
      have h1 := QRat.eqv_symm (QRat.mul_assoc_eqv depth G.mu (f1 + f2))
      have h2 := QRat.mul_congr (QRat.mul_comm_eqv depth G.mu) (QRat.eqv_refl (f1 + f2))
      have h3 := QRat.mul_assoc_eqv G.mu depth (f1 + f2)
      exact QRat.eqv_trans h1 (QRat.eqv_trans h2 h3)
    exact QRat.eqv_trans hswap (QRat.mul_congr (QRat.eqv_refl G.mu) hid)
  constructor
  · intro hslide
    have hscaled : depth * (G.mu * (f1 + f2)) ≤ depth * fz :=
      QRat.mul_le_mul_of_nonneg_left (QRat.le_of_lt hdepth_pos) hslide
    exact QRat.le_congr hmul_id (QRat.eqv_refl _) hscaled
  · intro hjam
    have hscaled : depth * (G.mu * (f1 + f2)) ≤ depth * fz :=
      QRat.le_congr (QRat.eqv_symm hmul_id) (QRat.eqv_refl _) hjam
    exact QRat.le_of_mul_le_mul_left hdepth_pos hscaled

end CadPegSafety
