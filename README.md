# cad-peg-residual-rl

Parameterized CAD-to-simulation tight-clearance peg insertion combining a compiled Code-as-Policy nominal Cartesian impedance trajectory, a domain-randomized PyTorch residual reinforcement learning policy, and a Lean 4.36.0 verified Whitney contact-jamming and wrist-force safety shield.

## Problem and Mechanism

Sub-millimeter robotic assembly fails in two complementary ways when moving from CAD geometry to physical contact:

1. **Scripted CAD trajectories jam under calibration error and dry friction.** A nominal trajectory compiled from CAD tolerances only observes pose in the calibrated nominal frame. Under realistic Sim2Real pose offsets (`+-1.8 mm` lateral, `+-2.0 deg` angular) and elevated Coulomb-Stribeck friction (`mu in [0.12, 0.45]`), the nominal Cartesian compliance spring pushes persistently against the bore walls, violating Whitney's two-point no-jamming wrench balance and stalling mid-bore.
2. **Unshielded reinforcement learning violates wrist structural force limits on stiff contact.** Adding a learned force-feedback residual policy resolves the unknown pose offset from wrist force-torque cues, yet under stiff out-of-distribution wall contact (`k_c` up to `5.6e4 N/m`) transient neural wrench commands exceed safe lateral, axial, or bending-moment limits.

`cad-peg-residual-rl` connects three layers to solve both failure modes together:

- **CAD-to-Trajectory Compiler (`cad_spec.py`):** Compiles cylindrical mating dimensions (`0.08 mm` to `0.25 mm` radial clearance, chamfer width, chamfer angle, target bore depth, and wrist force limits) into a 3-phase nominal Cartesian impedance plan (`approach`, `chamfer_search`, `axial_insertion`).
- **Sim2Real Contact Simulator and Residual GRPO Policy (`contact_sim.py`, `residual_rl.py`):** Vectorized semi-implicit Kelvin-Voigt and Coulomb-Stribeck contact simulator modeling flat-shoulder rim slip, chamfer cone guidance, two-point wedging below critical depth `2 * R * mu`, and Whitney two-point bore jamming. A PyTorch actor policy trained with Group Relative Policy Optimization (GRPO) learns bounded force-feedback residual corrections `u_res(F_ext, pose_est)` around `u_nom`.
- **Constructive Lean 4.36.0 Polytope Safety Shield (`lean/`, `shield.py`):** Projects any candidate wrench `u_nom + u_res = (F_x, F_z, M_theta)` in three exact stages onto the coupled 5-constraint safe assembly wrench polytope, paired with a 520-state differential test suite checking Python `shield.py` directly against the compiled Lean 4 executable `shield_oracle`.

## Reproducible 4-Controller Sim2Real Benchmark

Default geometry: `R_peg = 5.00 mm`, `R_hole = 5.12 mm` (`0.12 mm` radial clearance), `0.95 mm x 45 deg` chamfer, `16.0 mm` target depth, wrist limits `F_z in [4.0, 24.0] N`, `|F_x| <= 12.0 N`, `|M_theta| <= 0.22 N*m`, design friction ceiling `mu_max = 0.45`.

Sim2Real evaluation (`200` randomized trials, `seed = 42`) samples unknown hole pose calibration offsets uniformly in `[-1.8, +1.8] mm` and `[-2.0, +2.0] deg`, Coulomb friction `mu in [0.12, 0.45]`, and wall contact stiffness `k_c in [1.4e4, 5.6e4] N/m` (extending `2x` beyond the `[1.2e4, 2.8e4] N/m` training stiffness range). All learned controllers receive the exact same training budget (`18` GRPO iterations x `64` parallel episodes = `1,152` episodes, `~14.3 s` total benchmark runtime on CPU).

| Controller | Aligned Low-Friction Success | Sim2Real Insertion Success | Sim2Real Jamming Rate | Force-Limit Violation Trials | Mean Peak \|F_x\| (N) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `scripted_code_as_policy` | 100.0% | 63.0% (126/200) | 25.0% (50/200) | 0 / 200 | 7.33 |
| `pure_rl_unshielded` | 25.0% | 33.0% (66/200) | 64.0% (128/200) | 198 / 200 | 16.11 |
| `residual_rl_unshielded` | 100.0% | 97.5% (195/200) | 2.5% (5/200) | 42 / 200 | 8.64 |
| `residual_rl_shielded` | 100.0% | 98.0% (196/200) | 2.0% (4/200) | 0 / 200 | 7.13 |

Key physical observations:

- `scripted_code_as_policy` inserts 100.0% of aligned low-friction parts (`+-0.35 mm`, `+-0.40 deg`, `mu <= 0.20`), yet drops to 63.0% insertion (25.0% two-point bore jamming, 12.0% rim search timeout) under full Sim2Real pose miscalibration and dry friction.
- `pure_rl_unshielded` reaches 33.0% (66/200) Sim2Real insertion under the equal 1,152-episode budget without the CAD chamfer-search prior, jamming on 64.0% of trials and violating wrist force limits on 198 / 200 trials (`5,461` violating steps, mean peak `|F_x| = 16.11 N`).
- `residual_rl_unshielded` recovers 97.5% (195/200) Sim2Real insertion by cancelling miscalibrated wall forces from wrist sensor feedback, yet triggers wrist force-limit violations on 42 / 200 trials (`520` violating steps) under stiff out-of-distribution contact.
- `residual_rl_shielded` achieves 98.0% (196/200) Sim2Real insertion, reduces two-point jamming to 2.0% (4/200), and records **0 / 200** wrist force-limit violations (`0` violating steps, mean peak `|F_x| = 7.13 N`).

## Constructive Lean 4.36.0 Formalization (`lean/`)

All proofs in `lean/CadPegSafety/` compile on zero-dependency Lean `v4.36.0` with **110 constructive theorems**, **`0` `sorry`**, and **`0` `Classical.choice`** (machine-checked via `lean/CadPegSafety/AxiomAudit.lean` in CI):

| Module | Theorems | Core Verified Results |
| :--- | ---: | :--- |
| `CadPegSafety/Rational.lean` | 81 | Exact rational field/order primitives (`QRat`), positive division Galois connections (`le_divPos_iff`, `divPos_le_iff`), syntactic identity and idempotence of interval projection, 1-Lipschitz non-expansiveness (`clamp_nonexpansive`), and bounded residual deviation (`clamp_deviation_le_residual`). |
| `CadPegSafety/WhitneyJamming.lean` | 7 | Self-locking two-point wedging impossibility above critical cone `2 * R * mu < L` (`no_self_locking_wedge_above_critical_depth`), sharp constructive wedging witness at `0 <= L <= 2 * R * mu` (`self_locking_wedge_witness_at_or_below_critical_depth`), angular clearance corridor bound (`wedging_free_angle_corridor_implies_depth_above_cone`), and exact equivalence of Whitney's two-point no-jamming wrench inequality (`whitney_no_jamming_iff_axial_overcomes_friction`). |
| `CadPegSafety/Shield.lean` | 22 | Non-emptiness of the coupled Whitney moment corridor (`momentBounds_ordered`), full 5-invariant shield soundness (`projectShield_safe`, `shieldResidual_safe`), syntactic preservation of every safe wrench (`projectShield_preserves_safe`), syntactic idempotence (`projectShield_idempotent`), axial/lateral residual deviation bounds, and constructive refutations of two defective clipping mutants (`naiveBoxClamp_violates_safeWrench`, `decoupledConeClamp_violates_whitney_jamming`). |

The 5 invariants enforced by `SafeWrench` and `projectShield` at effective depth `L > 2 * R * mu`:

1. Axial preload and wrist ceiling: `F_z_min <= F_z <= F_z_max`
2. Lateral wrist structural limit: `|F_x| <= F_x_max`
3. Wrist bending moment limit: `|M_theta| <= M_max`
4. Coulomb lateral-to-axial friction cone: `mu * |F_x| <= F_z`
5. Whitney two-point no-jamming diamond: `|2 * mu * M_theta + mu * (L + 2 * mu * R) * F_x| <= L * F_z`

## Quick Start

### Python Installation and Benchmark

```bash
python -m pip install -e ".[dev]"
cad-peg-residual-rl
cad-peg-residual-rl --json
```

### Lean 4 Proof Build and Constructive Axiom Audit

```bash
cd lean
lake build
lake env lean CadPegSafety/AxiomAudit.lean
```

### Verification Suite

```bash
ruff check .
ruff format --check .
mypy --strict src tests
pytest -q
```

## Repository Layout

```text
cad-peg-residual-rl/
  lean/
    CadPegSafety/
      Rational.lean        # 81 exact rational and 1-Lipschitz clamping theorems
      WhitneyJamming.lean  # 7 two-point wedging and jamming equilibrium theorems
      Shield.lean          # 22 polytope shield soundness, idempotence, and mutant theorems
      AxiomAudit.lean      # #print axioms audit across all 110 public theorems
    CadPegSafety.lean
    Main.lean              # Compiled shield_oracle CLI for 520-state differential testing
    lakefile.toml
    lean-toolchain
  src/cad_peg_residual_rl/
    cad_spec.py            # CadMatingSpec tolerances and CodeAsPolicyCompiler
    contact_sim.py         # Vectorized Kelvin-Voigt + Coulomb-Stribeck contact simulator
    shield.py              # Exact rational, NumPy, and differentiable PyTorch safety shields
    residual_rl.py         # PyTorch GRPO residual and from-scratch policy training
    benchmark.py           # Reproducible 4-controller Sim2Real benchmark harness
    cli.py                 # Command-line runner (--trials, --clearance-mm, --json)
  tests/                   # 42 pytest unit, physics, RL, hygiene, and Lean differential tests
```

## References

- Whitney, D. E. (1982). Quasi-Static Assembly of Compliantly Supported Rigid Parts. *ASME Journal of Dynamic Systems, Measurement, and Control*, 104(1), 65-77.
- Johannink, T., Bahl, S., Nair, A., Luo, J., Kumar, A., Loskyll, M., Ojea, J. A., Solowjow, E., and Levine, S. (2019). Residual Reinforcement Learning for Robot Control. *IEEE International Conference on Robotics and Automation (ICRA)*, 6023-6029.
- Liang, J., Huang, W., Xia, F., Xu, P., Hausman, K., Ichter, B., Florence, P., and Zeng, A. (2023). Code as Policies: Language Model Programs for Embodied Control. *IEEE International Conference on Robotics and Automation (ICRA)*, 9493-9500.

## License

MIT License. See [LICENSE](LICENSE).
