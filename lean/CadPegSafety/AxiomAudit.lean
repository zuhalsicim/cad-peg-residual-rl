import CadPegSafety

/-
# Constructive Axiom Audit

Prints the axiom dependencies of all 110 public theorems across `Rational` (81),
`WhitneyJamming` (7), and `Shield` (22). CI verifies that all 110 theorem reports
are emitted and that neither `sorryAx` nor `Classical.choice` appears anywhere.
-/

-- Rational & Interval Projection Primitives (81 theorems)
#print axioms CadPegSafety.QRat.den_int_pos
#print axioms CadPegSafety.QRat.den_int_nonneg
#print axioms CadPegSafety.QRat.eqv_refl
#print axioms CadPegSafety.QRat.eqv_symm
#print axioms CadPegSafety.QRat.eqv_trans
#print axioms CadPegSafety.QRat.zero_le_iff
#print axioms CadPegSafety.QRat.zero_lt_iff
#print axioms CadPegSafety.QRat.lt_zero_iff
#print axioms CadPegSafety.QRat.two_pos
#print axioms CadPegSafety.QRat.two_nonneg
#print axioms CadPegSafety.QRat.natAbs_eq_of_pos
#print axioms CadPegSafety.QRat.le_divPos_iff
#print axioms CadPegSafety.QRat.divPos_le_iff
#print axioms CadPegSafety.QRat.not_lt_iff_le
#print axioms CadPegSafety.QRat.not_le_iff_lt
#print axioms CadPegSafety.QRat.le_refl
#print axioms CadPegSafety.QRat.le_of_lt
#print axioms CadPegSafety.QRat.le_of_eqv
#print axioms CadPegSafety.QRat.le_total
#print axioms CadPegSafety.QRat.le_trans
#print axioms CadPegSafety.QRat.lt_of_lt_of_le
#print axioms CadPegSafety.QRat.lt_of_le_of_lt
#print axioms CadPegSafety.QRat.le_congr
#print axioms CadPegSafety.QRat.lt_congr
#print axioms CadPegSafety.QRat.add_congr
#print axioms CadPegSafety.QRat.neg_congr
#print axioms CadPegSafety.QRat.sub_congr
#print axioms CadPegSafety.QRat.mul_congr
#print axioms CadPegSafety.QRat.add_comm_eqv
#print axioms CadPegSafety.QRat.add_assoc_eqv
#print axioms CadPegSafety.QRat.zero_add_eqv
#print axioms CadPegSafety.QRat.add_zero_eqv
#print axioms CadPegSafety.QRat.add_neg_eqv
#print axioms CadPegSafety.QRat.sub_self_eqv
#print axioms CadPegSafety.QRat.sub_add_cancel_eqv
#print axioms CadPegSafety.QRat.add_sub_cancel_eqv
#print axioms CadPegSafety.QRat.mul_comm_eqv
#print axioms CadPegSafety.QRat.mul_assoc_eqv
#print axioms CadPegSafety.QRat.neg_mul_eqv
#print axioms CadPegSafety.QRat.mul_neg_eqv
#print axioms CadPegSafety.QRat.left_distrib_eqv
#print axioms CadPegSafety.QRat.right_distrib_eqv
#print axioms CadPegSafety.QRat.neg_neg
#print axioms CadPegSafety.QRat.neg_le_neg_iff
#print axioms CadPegSafety.QRat.neg_le_iff
#print axioms CadPegSafety.QRat.le_neg_iff
#print axioms CadPegSafety.QRat.neg_nonpos_of_nonneg
#print axioms CadPegSafety.QRat.mul_nonneg
#print axioms CadPegSafety.QRat.mul_pos
#print axioms CadPegSafety.QRat.add_nonneg
#print axioms CadPegSafety.QRat.add_pos
#print axioms CadPegSafety.QRat.divPos_nonneg
#print axioms CadPegSafety.QRat.add_le_add_right
#print axioms CadPegSafety.QRat.add_le_add_left
#print axioms CadPegSafety.QRat.add_le_add
#print axioms CadPegSafety.QRat.sub_le_iff_le_add
#print axioms CadPegSafety.QRat.le_sub_iff_add_le
#print axioms CadPegSafety.QRat.mul_le_mul_of_nonneg_left
#print axioms CadPegSafety.QRat.mul_le_mul_of_nonneg_right
#print axioms CadPegSafety.QRat.le_of_mul_le_mul_left
#print axioms CadPegSafety.QRat.abs_nonneg
#print axioms CadPegSafety.QRat.le_abs_self
#print axioms CadPegSafety.QRat.neg_le_abs_self
#print axioms CadPegSafety.QRat.abs_le_iff
#print axioms CadPegSafety.QRat.abs_congr
#print axioms CadPegSafety.QRat.abs_neg_eqv
#print axioms CadPegSafety.QRat.abs_sub_comm_eqv
#print axioms CadPegSafety.QRat.abs_add_le
#print axioms CadPegSafety.QRat.min_le_left
#print axioms CadPegSafety.QRat.min_le_right
#print axioms CadPegSafety.QRat.le_min_iff
#print axioms CadPegSafety.QRat.le_max_left
#print axioms CadPegSafety.QRat.le_max_right
#print axioms CadPegSafety.QRat.max_le_iff
#print axioms CadPegSafety.QRat.clamp_ge_lo
#print axioms CadPegSafety.QRat.clamp_le_hi
#print axioms CadPegSafety.QRat.clamp_id_of_mem
#print axioms CadPegSafety.QRat.clamp_idempotent
#print axioms CadPegSafety.QRat.clamp_monotone
#print axioms CadPegSafety.QRat.clamp_nonexpansive
#print axioms CadPegSafety.QRat.clamp_deviation_le_residual

-- Whitney (1982) Two-Point Wedging & Jamming Mechanics (7 theorems)
#print axioms CadPegSafety.PegGeometry.clearanceGap_pos
#print axioms CadPegSafety.PegGeometry.criticalWedgeDepth_pos
#print axioms CadPegSafety.no_self_locking_wedge_above_critical_depth
#print axioms CadPegSafety.self_locking_wedge_witness_at_or_below_critical_depth
#print axioms CadPegSafety.wedging_free_angle_corridor_implies_depth_above_cone
#print axioms CadPegSafety.two_point_sliding_wrench_identity
#print axioms CadPegSafety.whitney_no_jamming_iff_axial_overcomes_friction

-- Residual RL Contact-Force & Jamming Safety Shield + Mutant Refutations (22 theorems)
#print axioms CadPegSafety.ShieldSpec.depth_pos
#print axioms CadPegSafety.ShieldSpec.twoMu_pos
#print axioms CadPegSafety.ShieldSpec.leverArm_pos
#print axioms CadPegSafety.ShieldSpec.jamSlope_pos
#print axioms CadPegSafety.lateralBound_nonneg
#print axioms CadPegSafety.lateralBound_neg_le_self
#print axioms CadPegSafety.momentBounds_ordered
#print axioms CadPegSafety.projectShield_axial_bounds
#print axioms CadPegSafety.projectShield_lateral_wrist_bound
#print axioms CadPegSafety.projectShield_coulomb_cone
#print axioms CadPegSafety.projectShield_moment_wrist_bound
#print axioms CadPegSafety.projectShield_whitney_no_jamming
#print axioms CadPegSafety.projectShield_safe
#print axioms CadPegSafety.shieldResidual_safe
#print axioms CadPegSafety.projectShield_preserves_safe
#print axioms CadPegSafety.projectShield_idempotent
#print axioms CadPegSafety.shieldResidual_zero_preserves_nominal
#print axioms CadPegSafety.projectShield_axial_nonexpansive
#print axioms CadPegSafety.shieldResidual_axial_deviation_bound
#print axioms CadPegSafety.shieldResidual_lateral_deviation_bound_fixed_fz
#print axioms CadPegSafety.naiveBoxClamp_violates_safeWrench
#print axioms CadPegSafety.decoupledConeClamp_violates_whitney_jamming
