"""Parameterized CAD mating specifications and Code-as-Policy nominal trajectory synthesis."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


class ImpedancePhase(StrEnum):
    """Discrete assembly stages compiled from CAD mating geometry."""

    APPROACH = "approach"
    CHAMFER_SEARCH = "chamfer_search"
    AXIAL_INSERTION = "axial_insertion"


@dataclass(frozen=True)
class CadMatingSpec:
    """Cylindrical peg-in-hole CAD feature dimensions and wrist structural limits in SI units."""

    hole_radius_m: float
    peg_radius_m: float
    chamfer_width_m: float
    chamfer_angle_rad: float
    target_depth_m: float
    fz_min_n: float
    fz_max_n: float
    fx_max_n: float
    m_max_nm: float
    design_mu_max: float = 0.45

    def __post_init__(self) -> None:
        if self.peg_radius_m <= 0.0:
            raise ValueError("peg_radius_m must be strictly positive")
        clearance = self.hole_radius_m - self.peg_radius_m
        if clearance <= 0.0:
            raise ValueError("hole_radius_m must strictly exceed peg_radius_m")
        if clearance < 0.05e-3 or clearance > 0.50e-3:
            raise ValueError(
                "radial clearance must lie within sub-millimeter bounds [0.05 mm, 0.50 mm]"
            )
        if self.chamfer_width_m <= 0.0:
            raise ValueError("chamfer_width_m must be strictly positive")
        if not (0.10 <= self.chamfer_angle_rad <= 1.45):
            raise ValueError("chamfer_angle_rad must lie in [0.10, 1.45] radians")
        if self.design_mu_max <= 0.0:
            raise ValueError("design_mu_max must be strictly positive")
        min_safe_depth = 2.0 * self.peg_radius_m * self.design_mu_max
        if self.target_depth_m <= min_safe_depth:
            raise ValueError(
                "target_depth_m must exceed Whitney critical wedging depth 2 * R * design_mu_max"
            )
        if self.fz_min_n < 0.0 or self.fz_max_n < self.fz_min_n:
            raise ValueError("axial force bounds must satisfy 0 <= fz_min_n <= fz_max_n")
        if self.fx_max_n <= 0.0 or self.m_max_nm <= 0.0:
            raise ValueError("fx_max_n and m_max_nm must be strictly positive")

    @classmethod
    def from_millimeters(
        cls,
        *,
        peg_radius_mm: float = 5.00,
        radial_clearance_mm: float = 0.12,
        chamfer_width_mm: float = 0.95,
        chamfer_angle_deg: float = 45.0,
        target_depth_mm: float = 16.0,
        fz_min_n: float = 4.0,
        fz_max_n: float = 24.0,
        fx_max_n: float = 12.0,
        m_max_nm: float = 0.22,
        design_mu_max: float = 0.45,
    ) -> CadMatingSpec:
        """Construct a tight-clearance CAD mating specification from millimeter tolerances."""
        if not (0.08 <= radial_clearance_mm <= 0.25):
            raise ValueError(
                "tight-clearance assembly class requires radial_clearance_mm in [0.08, 0.25]"
            )
        hole_radius_mm = peg_radius_mm + radial_clearance_mm
        return cls(
            hole_radius_m=hole_radius_mm * 1e-3,
            peg_radius_m=peg_radius_mm * 1e-3,
            chamfer_width_m=chamfer_width_mm * 1e-3,
            chamfer_angle_rad=math.radians(chamfer_angle_deg),
            target_depth_m=target_depth_mm * 1e-3,
            fz_min_n=fz_min_n,
            fz_max_n=fz_max_n,
            fx_max_n=fx_max_n,
            m_max_nm=m_max_nm,
            design_mu_max=design_mu_max,
        )

    @property
    def radial_clearance_m(self) -> float:
        """Radial clearance gap delta = R_hole - R_peg in meters."""
        return self.hole_radius_m - self.peg_radius_m

    @property
    def radial_clearance_mm(self) -> float:
        """Radial clearance gap in millimeters."""
        return self.radial_clearance_m * 1e3

    @property
    def clearance_ratio(self) -> float:
        """Dimensionless Whitney clearance ratio c = (R_hole - R_peg) / R_peg."""
        return self.radial_clearance_m / self.peg_radius_m

    @property
    def chamfer_capture_radius_m(self) -> float:
        """Outer radial capture boundary of the hole chamfer mouth in meters."""
        return self.radial_clearance_m + self.chamfer_width_m

    @property
    def chamfer_height_m(self) -> float:
        """Vertical height of the chamfer cone above the cylindrical bore entrance."""
        return self.chamfer_width_m * math.tan(self.chamfer_angle_rad)

    def critical_wedge_depth_m(self, mu: float) -> float:
        """Whitney critical two-point wedging depth L_wedge = 2 * R * mu."""
        if mu <= 0.0:
            raise ValueError("friction coefficient mu must be positive")
        return 2.0 * self.peg_radius_m * mu

    def max_wedge_free_tilt_rad(self, mu: float) -> float:
        """Angular wedging-free clearance corridor bound c / mu in radians."""
        if mu <= 0.0:
            raise ValueError("friction coefficient mu must be positive")
        return self.clearance_ratio / mu


def default_tight_peg_spec() -> CadMatingSpec:
    """Return the standard 10 mm precision peg specification with 0.12 mm radial clearance."""
    return CadMatingSpec.from_millimeters(
        peg_radius_mm=5.00,
        radial_clearance_mm=0.12,
        chamfer_width_mm=0.95,
        chamfer_angle_deg=45.0,
        target_depth_mm=16.0,
        fz_min_n=4.0,
        fz_max_n=24.0,
        fx_max_n=12.0,
        m_max_nm=0.22,
        design_mu_max=0.45,
    )


@dataclass(frozen=True)
class ImpedancePlan:
    """Compiled multi-phase Cartesian impedance gains and setpoints derived from CAD tolerances."""

    approach_z_m: float
    bore_entry_depth_m: float
    target_depth_m: float
    search_amplitude_m: float
    search_frequency_hz: float
    kp_x_approach: float
    kd_x_approach: float
    kp_x_insert: float
    kd_x_insert: float
    kp_theta_insert: float
    kd_theta_insert: float
    fz_approach_n: float
    fz_search_n: float
    fz_insert_n: float


class CodeAsPolicyCompiler:
    """Compile parameterized CAD tolerances into a 3-phase nominal Cartesian impedance policy."""

    def __init__(self, spec: CadMatingSpec) -> None:
        self.spec = spec
        self.plan = self._compile_plan()

    def _compile_plan(self) -> ImpedancePlan:
        s = self.spec
        # Lateral search sweeps 120 percent of chamfer width to locate the chamfer rim.
        search_amp = 1.20 * s.chamfer_width_m
        # Nominal Cartesian stiffnesses calibrated for well-aligned CAD parts:
        # Centers aligned parts cleanly while +-1.8 mm / +-2.0 deg miscalibration induces
        # persistent side force and moment that exceed Whitney jamming limits at high mu.
        kp_x_approach = min(8400.0, 0.80 * s.fx_max_n / max(s.chamfer_width_m, 5e-4))
        kp_x_insert = min(8000.0, 0.94 * s.fx_max_n / 1.3e-3)
        kp_theta_insert = min(8.6, 0.94 * s.m_max_nm / math.radians(1.4))
        return ImpedancePlan(
            approach_z_m=s.chamfer_height_m + 1.2e-3,
            bore_entry_depth_m=0.6e-3,
            target_depth_m=s.target_depth_m,
            search_amplitude_m=search_amp,
            search_frequency_hz=5.0,
            kp_x_approach=kp_x_approach,
            kd_x_approach=34.0,
            kp_x_insert=kp_x_insert,
            kd_x_insert=38.0,
            kp_theta_insert=kp_theta_insert,
            kd_theta_insert=0.05,
            fz_approach_n=max(s.fz_min_n + 1.0, 0.21 * s.fz_max_n),
            fz_search_n=max(s.fz_min_n + 3.0, 0.32 * s.fz_max_n),
            fz_insert_n=max(s.fz_min_n + 1.8, 0.24 * s.fz_max_n),
        )

    def classify_phase(self, z_est_m: float) -> ImpedancePhase:
        """Select the active scripted impedance stage from estimated axial tip position."""
        if z_est_m > self.spec.chamfer_height_m + 0.15e-3:
            return ImpedancePhase.APPROACH
        if z_est_m > -self.plan.bore_entry_depth_m:
            return ImpedancePhase.CHAMFER_SEARCH
        return ImpedancePhase.AXIAL_INSERTION

    def compute_nominal_wrench_batch(
        self,
        x_est_m: FloatArray,
        z_est_m: FloatArray,
        theta_est_rad: FloatArray,
        vx_est_m_s: FloatArray,
        omega_est_rad_s: FloatArray,
        time_s: FloatArray,
        stall_steps: FloatArray,
    ) -> FloatArray:
        """Evaluate vectorized nominal CAD policy wrenches `(fx, fz, m_theta)` for B envs."""
        p = self.plan
        s = self.spec
        batch_size = x_est_m.shape[0]
        wrench = np.zeros((batch_size, 3), dtype=np.float64)

        is_approach = z_est_m > (s.chamfer_height_m + 0.15e-3)
        is_insert = z_est_m <= -p.bore_entry_depth_m
        is_search = (~is_approach) & (~is_insert)

        # Phase 1: Approach toward nominal CAD hole origin (x_est = 0, theta_est = 0).
        if np.any(is_approach):
            fx_app = -p.kp_x_approach * x_est_m - p.kd_x_approach * vx_est_m_s
            m_app = -p.kp_theta_insert * theta_est_rad - p.kd_theta_insert * omega_est_rad_s
            wrench[is_approach, 0] = np.clip(
                fx_app[is_approach], -0.85 * s.fx_max_n, 0.85 * s.fx_max_n
            )
            wrench[is_approach, 1] = p.fz_approach_n
            wrench[is_approach, 2] = np.clip(
                m_app[is_approach], -0.85 * s.m_max_nm, 0.85 * s.m_max_nm
            )

        # Phase 2: Chamfer search with expanding sinusoidal dither when stalled on rim.
        if np.any(is_search):
            dither_gain = np.clip(0.25 + 0.75 * (stall_steps / 12.0), 0.25, 1.15)
            x_target = (
                dither_gain
                * p.search_amplitude_m
                * np.sin(2.0 * math.pi * p.search_frequency_hz * time_s)
            )
            fx_srch = p.kp_x_approach * (x_target - x_est_m) - p.kd_x_approach * vx_est_m_s
            m_srch = -p.kp_theta_insert * theta_est_rad - p.kd_theta_insert * omega_est_rad_s
            wrench[is_search, 0] = np.clip(
                fx_srch[is_search], -0.90 * s.fx_max_n, 0.90 * s.fx_max_n
            )
            wrench[is_search, 1] = p.fz_search_n
            wrench[is_search, 2] = np.clip(m_srch[is_search], -0.90 * s.m_max_nm, 0.90 * s.m_max_nm)

        # Phase 3: Compliant axial insertion holding nominal CAD centerline alignment.
        if np.any(is_insert):
            fx_ins = -p.kp_x_insert * x_est_m - p.kd_x_insert * vx_est_m_s
            m_ins = -p.kp_theta_insert * theta_est_rad - p.kd_theta_insert * omega_est_rad_s
            wrench[is_insert, 0] = np.clip(fx_ins[is_insert], -0.95 * s.fx_max_n, 0.95 * s.fx_max_n)
            wrench[is_insert, 1] = p.fz_insert_n
            wrench[is_insert, 2] = np.clip(m_ins[is_insert], -0.95 * s.m_max_nm, 0.95 * s.m_max_nm)

        return wrench
