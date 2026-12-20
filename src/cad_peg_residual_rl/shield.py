"""Runtime twin of the Lean 4 verified contact-force and Whitney jamming safety shield."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import torch
from numpy.typing import NDArray

from cad_peg_residual_rl.cad_spec import CadMatingSpec

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class WrenchExact:
    """Exact rational 3-component planar compliance wrench `(fx, fz, m_theta)`."""

    fx: Fraction
    fz: Fraction
    m_theta: Fraction


@dataclass(frozen=True)
class ShieldParamsExact:
    """Exact rational safety shield parameters matching Lean 4 `CadPegSafety.ShieldSpec`."""

    mu: Fraction
    radius: Fraction
    depth: Fraction
    fz_min: Fraction
    fz_max: Fraction
    fx_max: Fraction
    m_max: Fraction

    def __post_init__(self) -> None:
        if self.mu <= 0:
            raise ValueError("mu must be strictly positive")
        if self.radius <= 0:
            raise ValueError("radius must be strictly positive")
        if self.depth <= 2 * self.radius * self.mu:
            raise ValueError("depth must exceed 2 * radius * mu (wedging-free regime)")
        if self.fz_min < 0 or self.fz_max < self.fz_min:
            raise ValueError("axial bounds must satisfy 0 <= fz_min <= fz_max")
        if self.fx_max < 0 or self.m_max < 0:
            raise ValueError("fx_max and m_max must be non-negative")


def _clamp_fraction(lo: Fraction, hi: Fraction, x: Fraction) -> Fraction:
    if x < lo:
        return lo
    if hi < x:
        return hi
    return x


def is_safe_wrench_exact(params: ShieldParamsExact, u: WrenchExact) -> bool:
    """Evaluate the exact 5-invariant `SafeWrench` predicate from Lean 4."""
    two_mu = Fraction(2, 1) * params.mu
    lever_arm = params.depth + two_mu * params.radius
    jam_slope = params.mu * lever_arm
    return (
        params.fz_min <= u.fz <= params.fz_max
        and abs(u.fx) <= params.fx_max
        and abs(u.m_theta) <= params.m_max
        and params.mu * abs(u.fx) <= u.fz
        and abs(two_mu * u.m_theta + jam_slope * u.fx) <= params.depth * u.fz
    )


def project_shield_exact(params: ShieldParamsExact, u: WrenchExact) -> WrenchExact:
    """Exact rational 3-stage polytope projection matching `CadPegSafety.projectShield`."""
    two_mu = Fraction(2, 1) * params.mu
    lever_arm = params.depth + two_mu * params.radius
    jam_slope = params.mu * lever_arm

    fz_hat = _clamp_fraction(params.fz_min, params.fz_max, u.fz)
    cone_bound = fz_hat / params.mu
    jam_feasible_bound = (params.depth * fz_hat + two_mu * params.m_max) / jam_slope
    bx = min(params.fx_max, min(cone_bound, jam_feasible_bound))
    fx_hat = _clamp_fraction(-bx, bx, u.fx)

    jam_lo = (-(params.depth * fz_hat) - jam_slope * fx_hat) / two_mu
    jam_hi = (params.depth * fz_hat - jam_slope * fx_hat) / two_mu
    m_lo = max(-params.m_max, jam_lo)
    m_hi = min(params.m_max, jam_hi)
    m_hat = _clamp_fraction(m_lo, m_hi, u.m_theta)

    return WrenchExact(fx=fx_hat, fz=fz_hat, m_theta=m_hat)


@dataclass(frozen=True)
class ShieldParams:
    """Floating-point runtime safety shield parameters derived from a CAD mating spec."""

    mu: float
    radius_m: float
    min_effective_depth_m: float
    fz_min_n: float
    fz_max_n: float
    fx_max_n: float
    m_max_nm: float

    def __post_init__(self) -> None:
        if self.mu <= 0.0 or self.radius_m <= 0.0:
            raise ValueError("mu and radius_m must be strictly positive")
        if self.min_effective_depth_m <= 2.0 * self.radius_m * self.mu:
            raise ValueError("min_effective_depth_m must strictly exceed 2 * radius_m * mu")
        if self.fz_min_n < 0.0 or self.fz_max_n < self.fz_min_n:
            raise ValueError("axial bounds must satisfy 0 <= fz_min_n <= fz_max_n")
        if self.fx_max_n < 0.0 or self.m_max_nm < 0.0:
            raise ValueError("fx_max_n and m_max_nm must be non-negative")

    @classmethod
    def from_cad_spec(
        cls, spec: CadMatingSpec, *, depth_margin_factor: float = 1.15
    ) -> ShieldParams:
        """Construct runtime shield bounds certified against `spec.design_mu_max`."""
        if depth_margin_factor <= 1.0:
            raise ValueError("depth_margin_factor must exceed 1.0")
        min_depth = depth_margin_factor * 2.0 * spec.peg_radius_m * spec.design_mu_max
        return cls(
            mu=spec.design_mu_max,
            radius_m=spec.peg_radius_m,
            min_effective_depth_m=min_depth,
            fz_min_n=spec.fz_min_n,
            fz_max_n=spec.fz_max_n,
            fx_max_n=spec.fx_max_n,
            m_max_nm=spec.m_max_nm,
        )


def project_shield_array(
    params: ShieldParams,
    wrench: FloatArray,
    depth_m: FloatArray | float,
    *,
    inward_rel_eps: float = 1e-12,
) -> FloatArray:
    """Project `(B, 3)` or `(3,)` float64 wrenches onto the Lean-verified safe wrench polytope."""
    is_1d = wrench.ndim == 1
    u = np.atleast_2d(np.asarray(wrench, dtype=np.float64))
    batch_size = u.shape[0]

    if isinstance(depth_m, (int, float)):
        eff_depth = np.full(
            batch_size, max(float(depth_m), params.min_effective_depth_m), dtype=np.float64
        )
    else:
        eff_depth = np.maximum(np.asarray(depth_m, dtype=np.float64), params.min_effective_depth_m)

    scale = 1.0 - inward_rel_eps
    two_mu = 2.0 * params.mu
    lever_arm = eff_depth + two_mu * params.radius_m
    jam_slope = params.mu * lever_arm

    fz_hat = np.clip(u[:, 1], params.fz_min_n, params.fz_max_n)
    cone_bound = fz_hat / params.mu
    jam_feasible_bound = (eff_depth * fz_hat + two_mu * (params.m_max_nm * scale)) / jam_slope
    bx = scale * np.minimum(params.fx_max_n, np.minimum(cone_bound, jam_feasible_bound))
    bx = np.maximum(0.0, bx)
    fx_hat = np.clip(u[:, 0], -bx, bx)

    jam_lo = (-(eff_depth * fz_hat) - jam_slope * fx_hat) / two_mu
    jam_hi = (eff_depth * fz_hat - jam_slope * fx_hat) / two_mu
    m_lo_raw = np.maximum(-params.m_max_nm * scale, jam_lo)
    m_hi_raw = np.minimum(params.m_max_nm * scale, jam_hi)
    m_mid = 0.5 * (m_lo_raw + m_hi_raw)
    m_half = np.maximum(0.0, 0.5 * (m_hi_raw - m_lo_raw) * scale)
    m_hat = np.clip(u[:, 2], m_mid - m_half, m_mid + m_half)

    out = np.stack([fx_hat, fz_hat, m_hat], axis=-1)
    if is_1d:
        return np.asarray(out[0], dtype=np.float64)
    return out


def project_shield_tensor(
    params: ShieldParams,
    wrench: torch.Tensor,
    depth_m: torch.Tensor,
) -> torch.Tensor:
    """Differentiable PyTorch 3-stage polytope projection for residual policy training."""
    eff_depth = torch.clamp(depth_m, min=params.min_effective_depth_m)
    two_mu = 2.0 * params.mu
    lever_arm = eff_depth + two_mu * params.radius_m
    jam_slope = params.mu * lever_arm

    fz_hat = torch.clamp(wrench[:, 1], min=params.fz_min_n, max=params.fz_max_n)
    cone_bound = fz_hat / params.mu
    jam_feasible_bound = (eff_depth * fz_hat + two_mu * params.m_max_nm) / jam_slope
    fx_cap = torch.full_like(cone_bound, params.fx_max_n)
    bx = torch.minimum(fx_cap, torch.minimum(cone_bound, jam_feasible_bound))
    fx_hat = torch.clamp(wrench[:, 0], min=-bx, max=bx)

    jam_lo = (-(eff_depth * fz_hat) - jam_slope * fx_hat) / two_mu
    jam_hi = (eff_depth * fz_hat - jam_slope * fx_hat) / two_mu
    m_cap = torch.full_like(jam_lo, params.m_max_nm)
    m_lo = torch.maximum(-m_cap, jam_lo)
    m_hi = torch.minimum(m_cap, jam_hi)
    m_hat = torch.clamp(wrench[:, 2], min=m_lo, max=m_hi)

    return torch.stack([fx_hat, fz_hat, m_hat], dim=-1)


def is_safe_wrench_array(
    params: ShieldParams,
    wrench: FloatArray,
    depth_m: FloatArray | float,
    *,
    atol: float = 1e-9,
) -> NDArray[np.bool_]:
    """Check all 5 safety invariants across a `(B, 3)` or `(3,)` float64 wrench array."""
    u = np.atleast_2d(np.asarray(wrench, dtype=np.float64))
    batch_size = u.shape[0]
    if isinstance(depth_m, (int, float)):
        eff_depth = np.full(
            batch_size, max(float(depth_m), params.min_effective_depth_m), dtype=np.float64
        )
    else:
        eff_depth = np.maximum(np.asarray(depth_m, dtype=np.float64), params.min_effective_depth_m)

    two_mu = 2.0 * params.mu
    jam_slope = params.mu * (eff_depth + two_mu * params.radius_m)

    fx = u[:, 0]
    fz = u[:, 1]
    m_theta = u[:, 2]

    c_axial = (fz >= params.fz_min_n - atol) & (fz <= params.fz_max_n + atol)
    c_fx = np.abs(fx) <= params.fx_max_n + atol
    c_m = np.abs(m_theta) <= params.m_max_nm + atol
    c_cone = params.mu * np.abs(fx) <= fz + atol
    c_jam = np.abs(two_mu * m_theta + jam_slope * fx) <= eff_depth * fz + atol
    return np.asarray(c_axial & c_fx & c_m & c_cone & c_jam, dtype=np.bool_)
