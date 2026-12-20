"""Tests for exact rational, vectorized NumPy, and differentiable PyTorch safety shields."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import torch

from cad_peg_residual_rl.cad_spec import default_tight_peg_spec
from cad_peg_residual_rl.shield import (
    ShieldParams,
    ShieldParamsExact,
    WrenchExact,
    is_safe_wrench_array,
    is_safe_wrench_exact,
    project_shield_array,
    project_shield_exact,
    project_shield_tensor,
)


def _benchmark_exact_params() -> ShieldParamsExact:
    return ShieldParamsExact(
        mu=Fraction(2, 5),
        radius=Fraction(5, 1000),
        depth=Fraction(10, 1000),
        fz_min=Fraction(4, 1),
        fz_max=Fraction(25, 1),
        fx_max=Fraction(12, 1),
        m_max=Fraction(200, 1000),
    )


def test_exact_shield_enforces_invariants_across_1000_adversarial_actions() -> None:
    params = _benchmark_exact_params()
    rng = np.random.default_rng(101)
    violations = 0
    for _ in range(1000):
        fx_n = int(rng.integers(-50_000, 50_001))
        fz_n = int(rng.integers(-20_000, 80_001))
        m_n = int(rng.integers(-5_000, 5_001))
        u_adv = WrenchExact(
            fx=Fraction(fx_n, 100),
            fz=Fraction(fz_n, 100),
            m_theta=Fraction(m_n, 1000),
        )
        projected = project_shield_exact(params, u_adv)
        if not is_safe_wrench_exact(params, projected):
            violations += 1
    assert violations == 0


def test_exact_shield_preserves_safe_nominal_and_is_idempotent() -> None:
    params = _benchmark_exact_params()
    u_safe = WrenchExact(
        fx=Fraction(3, 2),
        fz=Fraction(10, 1),
        m_theta=Fraction(-1, 50),
    )
    assert is_safe_wrench_exact(params, u_safe)
    assert project_shield_exact(params, u_safe) == u_safe

    rng = np.random.default_rng(202)
    for _ in range(200):
        u_any = WrenchExact(
            fx=Fraction(int(rng.integers(-300, 301)), 10),
            fz=Fraction(int(rng.integers(-100, 401)), 10),
            m_theta=Fraction(int(rng.integers(-400, 401)), 1000),
        )
        once = project_shield_exact(params, u_any)
        twice = project_shield_exact(params, once)
        assert twice == once


def test_exact_shield_axial_and_fixed_fz_lateral_deviation_bounds() -> None:
    params = _benchmark_exact_params()
    u_nom = WrenchExact(fx=Fraction(1, 1), fz=Fraction(12, 1), m_theta=Fraction(0, 1))
    assert is_safe_wrench_exact(params, u_nom)

    rng = np.random.default_rng(303)
    for _ in range(200):
        dfx = Fraction(int(rng.integers(-250, 251)), 10)
        dfz = Fraction(int(rng.integers(-250, 251)), 10)
        dm = Fraction(int(rng.integers(-500, 501)), 1000)

        u_sum = WrenchExact(fx=u_nom.fx + dfx, fz=u_nom.fz + dfz, m_theta=u_nom.m_theta + dm)
        proj = project_shield_exact(params, u_sum)
        assert abs(proj.fz - u_nom.fz) <= abs(dfz)

        u_fixed_fz = WrenchExact(fx=u_nom.fx + dfx, fz=u_nom.fz, m_theta=u_nom.m_theta + dm)
        proj_fixed = project_shield_exact(params, u_fixed_fz)
        assert abs(proj_fixed.fx - u_nom.fx) <= abs(dfx)


def test_lean_mutant_refutations_reproduced_in_exact_runtime() -> None:
    params = _benchmark_exact_params()

    # Mutant 1: naive box clamp passes box limits yet violates Coulomb cone at fz = 4, fx = 12.
    u_bad1 = WrenchExact(fx=Fraction(20, 1), fz=Fraction(4, 1), m_theta=Fraction(0, 1))
    naive_box = WrenchExact(
        fx=min(params.fx_max, max(-params.fx_max, u_bad1.fx)),
        fz=min(params.fz_max, max(params.fz_min, u_bad1.fz)),
        m_theta=min(params.m_max, max(-params.m_max, u_bad1.m_theta)),
    )
    assert not is_safe_wrench_exact(params, naive_box)
    assert is_safe_wrench_exact(params, project_shield_exact(params, u_bad1))

    # Mutant 2: decoupled cone clamp satisfies box + mu*|fx| <= fz yet violates Whitney jamming.
    u_bad2 = WrenchExact(fx=Fraction(12, 1), fz=Fraction(4, 1), m_theta=Fraction(180, 1000))
    bx_cone = min(params.fx_max, Fraction(4, 1) / params.mu)
    decoupled = WrenchExact(
        fx=min(bx_cone, max(-bx_cone, u_bad2.fx)),
        fz=Fraction(4, 1),
        m_theta=min(params.m_max, max(-params.m_max, u_bad2.m_theta)),
    )
    assert params.mu * abs(decoupled.fx) <= decoupled.fz
    assert not is_safe_wrench_exact(params, decoupled)
    assert is_safe_wrench_exact(params, project_shield_exact(params, u_bad2))


def test_float64_shield_satisfies_exact_rational_predicate_across_1000_adversarial_actions() -> (
    None
):
    spec = default_tight_peg_spec()
    f_params = ShieldParams.from_cad_spec(spec)
    rng = np.random.default_rng(404)

    adv_wrenches = rng.uniform(
        low=[-250.0, -100.0, -4.0],
        high=[250.0, 250.0, 4.0],
        size=(1000, 3),
    )
    depths = rng.uniform(0.0, 0.018, size=1000)
    projected = project_shield_array(f_params, adv_wrenches, depths)

    assert np.all(is_safe_wrench_array(f_params, projected, depths, atol=0.0))

    # Convert every float64 output and parameter to exact Fraction and verify zero IEEE-754 drift.
    mu_q = Fraction(f_params.mu)
    r_q = Fraction(f_params.radius_m)
    fz_min_q = Fraction(f_params.fz_min_n)
    fz_max_q = Fraction(f_params.fz_max_n)
    fx_max_q = Fraction(f_params.fx_max_n)
    m_max_q = Fraction(f_params.m_max_nm)

    for i in range(1000):
        eff_d = max(float(depths[i]), f_params.min_effective_depth_m)
        exact_p = ShieldParamsExact(
            mu=mu_q,
            radius=r_q,
            depth=Fraction(eff_d),
            fz_min=fz_min_q,
            fz_max=fz_max_q,
            fx_max=fx_max_q,
            m_max=m_max_q,
        )
        u_q = WrenchExact(
            fx=Fraction(float(projected[i, 0])),
            fz=Fraction(float(projected[i, 1])),
            m_theta=Fraction(float(projected[i, 2])),
        )
        assert is_safe_wrench_exact(exact_p, u_q)


def test_single_1d_wrench_projection_shape() -> None:
    spec = default_tight_peg_spec()
    params = ShieldParams.from_cad_spec(spec)
    u_1d = np.array([30.0, 10.0, -0.9], dtype=np.float64)
    out = project_shield_array(params, u_1d, 0.008)
    assert out.shape == (3,)
    assert bool(is_safe_wrench_array(params, out, 0.008)[0])


def test_pytorch_shield_matches_numpy_and_backpropagates_gradients() -> None:
    spec = default_tight_peg_spec()
    params = ShieldParams.from_cad_spec(spec)
    rng = np.random.default_rng(505)
    u_np = rng.uniform(low=[-18.0, 1.0, -0.35], high=[18.0, 30.0, 0.35], size=(32, 3))
    d_np = rng.uniform(0.002, 0.016, size=32)

    expected = project_shield_array(params, u_np, d_np, inward_rel_eps=0.0)
    u_t = torch.tensor(u_np, dtype=torch.float64, requires_grad=True)
    d_t = torch.tensor(d_np, dtype=torch.float64)

    out_t = project_shield_tensor(params, u_t, d_t)
    np.testing.assert_allclose(out_t.detach().numpy(), expected, rtol=1e-12, atol=1e-12)

    loss = (out_t * out_t).sum()
    grads = torch.autograd.grad(loss, [u_t])[0]
    assert torch.all(torch.isfinite(grads))
    assert float(torch.abs(grads).sum().item()) > 0.0


def test_shield_params_rejects_invalid_wedging_depth() -> None:
    try:
        ShieldParamsExact(
            mu=Fraction(1, 2),
            radius=Fraction(5, 1000),
            depth=Fraction(5, 1000),
            fz_min=Fraction(2, 1),
            fz_max=Fraction(10, 1),
            fx_max=Fraction(5, 1),
            m_max=Fraction(1, 10),
        )
    except ValueError:
        return
    raise AssertionError("Expected ValueError when depth <= 2 * radius * mu")
