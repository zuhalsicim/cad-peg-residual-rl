"""Tests for Kelvin-Voigt contact dynamics, Stribeck friction, and Whitney wedging/jamming."""

from __future__ import annotations

import math

import numpy as np

from cad_peg_residual_rl.cad_spec import default_tight_peg_spec
from cad_peg_residual_rl.contact_sim import DomainRandomizationConfig, VectorizedContactPegEnv


def test_aligned_low_friction_scripted_policy_succeeds() -> None:
    spec = default_tight_peg_spec()
    env = VectorizedContactPegEnv(
        spec=spec,
        batch_size=32,
        domain_rand=DomainRandomizationConfig.aligned_low_friction(),
        max_steps=150,
    )
    env.reset(np.random.default_rng(7))
    for _ in range(150):
        u_nom = env.get_nominal_wrench()
        _, _, done = env.step(u_nom)
        if np.all(done):
            break
    summary = env.summarize()
    assert summary.insertion_success_rate >= 0.90
    assert summary.jam_count == 0


def test_scripted_policy_jams_under_extreme_offset_and_high_friction() -> None:
    spec = default_tight_peg_spec()
    severe_dr = DomainRandomizationConfig(
        pose_offset_x_mm=(1.65, 1.80),
        pose_offset_theta_deg=(1.70, 2.00),
        friction_mu_range=(0.40, 0.45),
        contact_stiffness_n_per_m=(3.0e4, 4.5e4),
    )
    env = VectorizedContactPegEnv(spec=spec, batch_size=24, domain_rand=severe_dr, max_steps=150)
    env.reset(np.random.default_rng(11))
    for _ in range(150):
        _, _, done = env.step(env.get_nominal_wrench())
        if np.all(done):
            break
    summary = env.summarize()
    assert summary.jam_rate >= 0.70


def test_two_point_wedging_triggers_below_critical_depth() -> None:
    spec = default_tight_peg_spec()
    env = VectorizedContactPegEnv(spec=spec, batch_size=4, max_steps=60)
    env.reset(np.random.default_rng(3))
    # Place peg shallow inside bore (depth 1.8 mm < 2 * 5 mm * 0.42 = 4.2 mm) with steep tilt.
    env.mu_coulomb[:] = 0.42
    env.x_true[:] = spec.radial_clearance_m
    env.z_true[:] = -1.8e-3
    env.theta_true[:] = math.radians(4.5)

    # Apply strong rotational torque driving two-point opposing wall compression.
    wrench = np.tile(np.array([6.0, 5.0, 0.20], dtype=np.float64), (4, 1))
    for _ in range(35):
        env.step(wrench)

    assert np.all(env.wedged)
    assert np.all(env.jammed)
    assert np.all(env.current_depth_m < 2.5e-3)


def test_two_point_jamming_vs_jamming_free_sliding_above_critical_depth() -> None:
    spec = default_tight_peg_spec()
    env = VectorizedContactPegEnv(spec=spec, batch_size=2, max_steps=80)
    env.reset(np.random.default_rng(5))
    # Both episodes start at depth 8.0 mm (> 2 * R * mu = 4.0 mm, wedging-free regime).
    env.mu_coulomb[:] = 0.40
    env.k_contact[:] = 3.5e4
    env.x_true[:] = 0.0
    env.z_true[:] = -8.0e-3
    env.theta_true[:] = 0.0

    # Episode 0 commands off-axis wrench violating Whitney's jamming diamond;
    # Episode 1 commands centered axial insertion wrench inside Whitney's diamond.
    cmd = np.array(
        [
            [11.5, 4.2, 0.21],
            [0.0, 14.0, 0.0],
        ],
        dtype=np.float64,
    )
    for _ in range(60):
        env.step(cmd)

    assert not bool(env.wedged[0])
    assert bool(env.jammed[0])
    assert not bool(env.succeeded[0])
    assert bool(env.succeeded[1])


def test_stribeck_friction_stiction_exceeds_high_speed_coulomb() -> None:
    spec = default_tight_peg_spec()
    env = VectorizedContactPegEnv(spec=spec, batch_size=2)
    env.reset(np.random.default_rng(9))
    env.mu_coulomb[:] = 0.30
    mu_zero = env._stribeck_mu(np.array([0.0, 0.0], dtype=np.float64))
    mu_fast = env._stribeck_mu(np.array([0.05, 0.05], dtype=np.float64))
    assert np.all(mu_zero > mu_fast)
    assert math.isclose(float(mu_zero[0]), 0.30 * 1.15, rel_tol=1e-6)
    assert math.isclose(float(mu_fast[0]), 0.30, rel_tol=1e-3)


def test_shielded_execution_prevents_wrist_violations_under_extreme_stiffness() -> None:
    spec = default_tight_peg_spec()
    stiff_dr = DomainRandomizationConfig(
        pose_offset_x_mm=(-1.8, 1.8),
        pose_offset_theta_deg=(-2.0, 2.0),
        friction_mu_range=(0.35, 0.45),
        contact_stiffness_n_per_m=(2.5e5, 5.0e5),
    )
    env = VectorizedContactPegEnv(spec=spec, batch_size=32, domain_rand=stiff_dr, max_steps=60)
    rng = np.random.default_rng(19)
    env.reset(rng)
    for _ in range(60):
        adversarial = rng.uniform(
            low=[-80.0, -30.0, -2.0],
            high=[80.0, 90.0, 2.0],
            size=(32, 3),
        )
        safe_cmd = env.apply_shield(adversarial)
        env.step(safe_cmd)

    summary = env.summarize()
    assert summary.force_violation_episode_count == 0
    assert summary.total_force_violation_steps == 0


def test_unshielded_spike_triggers_wrist_violation_under_stiff_contact() -> None:
    spec = default_tight_peg_spec()
    stiff_dr = DomainRandomizationConfig(
        pose_offset_x_mm=(1.5, 1.7),
        pose_offset_theta_deg=(1.5, 1.8),
        friction_mu_range=(0.35, 0.42),
        contact_stiffness_n_per_m=(4.5e4, 5.5e4),
    )
    env = VectorizedContactPegEnv(spec=spec, batch_size=8, domain_rand=stiff_dr, max_steps=30)
    env.reset(np.random.default_rng(23))
    env.z_true[:] = -5.0e-3
    spike = np.tile(np.array([18.0, 12.0, 0.30], dtype=np.float64), (8, 1))
    for _ in range(8):
        env.step(spike)

    summary = env.summarize()
    assert summary.force_violation_episode_count == 8
