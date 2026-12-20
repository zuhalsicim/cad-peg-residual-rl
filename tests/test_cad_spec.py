"""Tests for parameterized CAD mating specifications and Code-as-Policy compilation."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cad_peg_residual_rl.cad_spec import (
    CadMatingSpec,
    CodeAsPolicyCompiler,
    ImpedancePhase,
    default_tight_peg_spec,
)


def test_default_tight_peg_spec_geometry() -> None:
    spec = default_tight_peg_spec()
    assert math.isclose(spec.peg_radius_m, 5.0e-3)
    assert math.isclose(spec.radial_clearance_mm, 0.12)
    assert math.isclose(spec.clearance_ratio, 0.12 / 5.0)
    assert math.isclose(spec.chamfer_capture_radius_m, 1.07e-3)
    assert math.isclose(spec.chamfer_height_m, 0.95e-3)
    assert math.isclose(spec.critical_wedge_depth_m(0.25), 2.5e-3)
    assert math.isclose(spec.max_wedge_free_tilt_rad(0.24), 0.10)


@pytest.mark.parametrize("clearance_mm", [0.08, 0.12, 0.18, 0.25])
def test_tight_clearance_band_accepted(clearance_mm: float) -> None:
    spec = CadMatingSpec.from_millimeters(radial_clearance_mm=clearance_mm)
    assert math.isclose(spec.radial_clearance_mm, clearance_mm)
    compiler = CodeAsPolicyCompiler(spec)
    assert compiler.plan.search_amplitude_m > 0.0
    assert spec.fz_min_n <= compiler.plan.fz_insert_n <= spec.fz_max_n


@pytest.mark.parametrize("bad_clearance_mm", [0.03, 0.079, 0.251, 0.60])
def test_from_millimeters_rejects_out_of_band_clearance(bad_clearance_mm: float) -> None:
    with pytest.raises(ValueError, match="radial_clearance_mm"):
        CadMatingSpec.from_millimeters(radial_clearance_mm=bad_clearance_mm)


def test_spec_rejects_nonpositive_or_inverted_dimensions() -> None:
    with pytest.raises(ValueError, match="peg_radius_m"):
        CadMatingSpec(
            hole_radius_m=5.1e-3,
            peg_radius_m=0.0,
            chamfer_width_m=1.5e-3,
            chamfer_angle_rad=0.78,
            target_depth_m=15e-3,
            fz_min_n=4.0,
            fz_max_n=20.0,
            fx_max_n=10.0,
            m_max_nm=0.2,
        )
    with pytest.raises(ValueError, match="strictly exceed"):
        CadMatingSpec(
            hole_radius_m=5.0e-3,
            peg_radius_m=5.0e-3,
            chamfer_width_m=1.5e-3,
            chamfer_angle_rad=0.78,
            target_depth_m=15e-3,
            fz_min_n=4.0,
            fz_max_n=20.0,
            fx_max_n=10.0,
            m_max_nm=0.2,
        )


def test_spec_rejects_shallow_depth_below_whitney_wedging_limit() -> None:
    with pytest.raises(ValueError, match="wedging depth"):
        CadMatingSpec.from_millimeters(
            peg_radius_mm=5.0,
            radial_clearance_mm=0.12,
            target_depth_mm=4.0,
            design_mu_max=0.45,
        )


def test_spec_rejects_invalid_force_limits() -> None:
    with pytest.raises(ValueError, match="axial force bounds"):
        CadMatingSpec.from_millimeters(fz_min_n=25.0, fz_max_n=20.0)
    with pytest.raises(ValueError, match="strictly positive"):
        CadMatingSpec.from_millimeters(fx_max_n=-1.0)


def test_code_as_policy_phase_classification() -> None:
    spec = default_tight_peg_spec()
    compiler = CodeAsPolicyCompiler(spec)
    assert compiler.classify_phase(spec.chamfer_height_m + 1.0e-3) == ImpedancePhase.APPROACH
    assert compiler.classify_phase(0.4e-3) == ImpedancePhase.CHAMFER_SEARCH
    assert compiler.classify_phase(-2.0e-3) == ImpedancePhase.AXIAL_INSERTION


def test_code_as_policy_nominal_wrench_bounds_across_phases() -> None:
    spec = default_tight_peg_spec()
    compiler = CodeAsPolicyCompiler(spec)
    x_est = np.array([0.8e-3, -1.2e-3, 1.5e-3], dtype=np.float64)
    z_est = np.array([3.0e-3, 0.3e-3, -6.0e-3], dtype=np.float64)
    theta_est = np.radians(np.array([0.5, -1.0, 1.4], dtype=np.float64))
    zeros = np.zeros(3, dtype=np.float64)
    time_s = np.array([0.05, 0.22, 0.65], dtype=np.float64)
    stalls = np.array([0.0, 8.0, 0.0], dtype=np.float64)

    wrenches = compiler.compute_nominal_wrench_batch(
        x_est_m=x_est,
        z_est_m=z_est,
        theta_est_rad=theta_est,
        vx_est_m_s=zeros,
        omega_est_rad_s=zeros,
        time_s=time_s,
        stall_steps=stalls,
    )
    assert wrenches.shape == (3, 3)
    assert np.all(np.abs(wrenches[:, 0]) <= spec.fx_max_n)
    assert np.all((wrenches[:, 1] >= spec.fz_min_n) & (wrenches[:, 1] <= spec.fz_max_n))
    assert np.all(np.abs(wrenches[:, 2]) <= spec.m_max_nm)
