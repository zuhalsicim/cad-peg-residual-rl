"""Vectorized Kelvin-Voigt + Coulomb-Stribeck tight-clearance peg-in-hole contact simulator."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cad_peg_residual_rl.cad_spec import CadMatingSpec, CodeAsPolicyCompiler
from cad_peg_residual_rl.shield import ShieldParams, project_shield_array

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class DomainRandomizationConfig:
    """Sim2Real domain randomization ranges over pose calibration, friction, and stiffness."""

    pose_offset_x_mm: tuple[float, float] = (-1.8, 1.8)
    pose_offset_theta_deg: tuple[float, float] = (-2.0, 2.0)
    friction_mu_range: tuple[float, float] = (0.12, 0.45)
    contact_stiffness_n_per_m: tuple[float, float] = (1.2e4, 2.8e4)

    @classmethod
    def aligned_low_friction(cls) -> DomainRandomizationConfig:
        """Nominal well-calibrated low-friction assembly regime."""
        return cls(
            pose_offset_x_mm=(-0.35, 0.35),
            pose_offset_theta_deg=(-0.40, 0.40),
            friction_mu_range=(0.12, 0.20),
            contact_stiffness_n_per_m=(1.8e4, 2.4e4),
        )

    @classmethod
    def sim2real_evaluation(cls) -> DomainRandomizationConfig:
        """Full Sim2Real range including stiff out-of-distribution contact walls."""
        return cls(
            pose_offset_x_mm=(-1.8, 1.8),
            pose_offset_theta_deg=(-2.0, 2.0),
            friction_mu_range=(0.12, 0.45),
            contact_stiffness_n_per_m=(1.4e4, 5.6e4),
        )


@dataclass(frozen=True)
class EpisodeBatchSummary:
    """Aggregated physical outcomes across a batch of parallel insertion episodes."""

    num_episodes: int
    insertion_success_count: int
    jam_count: int
    force_violation_episode_count: int
    total_force_violation_steps: int
    mean_final_depth_mm: float
    mean_peak_fx_n: float
    mean_peak_fz_n: float
    mean_peak_moment_nm: float

    @property
    def insertion_success_rate(self) -> float:
        return self.insertion_success_count / max(1, self.num_episodes)

    @property
    def jam_rate(self) -> float:
        return self.jam_count / max(1, self.num_episodes)


class VectorizedContactPegEnv:
    """Vectorized planar 3-DOF compliant peg-in-hole contact simulator with two-point jamming."""

    OBS_DIM: int = 10
    ACT_DIM: int = 3

    def __init__(
        self,
        spec: CadMatingSpec,
        batch_size: int,
        *,
        domain_rand: DomainRandomizationConfig | None = None,
        max_steps: int = 125,
        control_dt_s: float = 0.01,
        substeps: int = 3,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.spec = spec
        self.batch_size = batch_size
        self.domain_rand = domain_rand or DomainRandomizationConfig()
        self.max_steps = max_steps
        self.control_dt_s = control_dt_s
        self.substeps = substeps
        self.sub_dt_s = control_dt_s / float(substeps)

        self.compiler = CodeAsPolicyCompiler(spec)
        self.shield_params = ShieldParams.from_cad_spec(spec)

        # Overdamped Cartesian wrist admittance damping coefficients.
        self.damping_x = 45.0
        self.damping_z = 165.0
        self.damping_theta = 0.055
        self.stribeck_vel_m_s = 2.5e-3

        # Allocate vectorized physical state arrays in true hole frame (x, z, theta).
        # z > 0 is above bore; z in [0, chamfer_height] is chamfer cone; z < 0 is inside bore.
        self.x_true = np.zeros(batch_size, dtype=np.float64)
        self.z_true = np.zeros(batch_size, dtype=np.float64)
        self.theta_true = np.zeros(batch_size, dtype=np.float64)
        self.vx = np.zeros(batch_size, dtype=np.float64)
        self.vz = np.zeros(batch_size, dtype=np.float64)
        self.omega = np.zeros(batch_size, dtype=np.float64)

        # Realized Kelvin-Voigt contact reaction wrench measured on the wrist sensor.
        self.fx_contact = np.zeros(batch_size, dtype=np.float64)
        self.fz_contact = np.zeros(batch_size, dtype=np.float64)
        self.m_contact = np.zeros(batch_size, dtype=np.float64)

        # Unknown Sim2Real calibration and surface parameters per episode.
        self.offset_x = np.zeros(batch_size, dtype=np.float64)
        self.offset_theta = np.zeros(batch_size, dtype=np.float64)
        self.mu_coulomb = np.zeros(batch_size, dtype=np.float64)
        self.k_contact = np.zeros(batch_size, dtype=np.float64)

        # Episode tracking counters and terminal flags.
        self.step_count = np.zeros(batch_size, dtype=np.int32)
        self.stall_steps = np.zeros(batch_size, dtype=np.float64)
        self.bore_jam_steps = np.zeros(batch_size, dtype=np.int32)
        self.entered_bore = np.zeros(batch_size, dtype=np.bool_)
        self.succeeded = np.zeros(batch_size, dtype=np.bool_)
        self.jammed = np.zeros(batch_size, dtype=np.bool_)
        self.wedged = np.zeros(batch_size, dtype=np.bool_)
        self.episode_force_violated = np.zeros(batch_size, dtype=np.bool_)
        self.force_violation_steps = np.zeros(batch_size, dtype=np.int32)
        self.peak_fx = np.zeros(batch_size, dtype=np.float64)
        self.peak_fz = np.zeros(batch_size, dtype=np.float64)
        self.peak_m = np.zeros(batch_size, dtype=np.float64)

    def reset(self, rng: np.random.Generator) -> FloatArray:
        """Sample Sim2Real domain-randomized hole offsets, friction, and contact stiffness."""
        dr = self.domain_rand
        b = self.batch_size
        self.offset_x = rng.uniform(dr.pose_offset_x_mm[0], dr.pose_offset_x_mm[1], size=b) * 1e-3
        self.offset_theta = np.radians(
            rng.uniform(dr.pose_offset_theta_deg[0], dr.pose_offset_theta_deg[1], size=b)
        )
        self.mu_coulomb = rng.uniform(dr.friction_mu_range[0], dr.friction_mu_range[1], size=b)
        self.k_contact = rng.uniform(
            dr.contact_stiffness_n_per_m[0], dr.contact_stiffness_n_per_m[1], size=b
        )

        # Peg starts centered in the nominal (miscalibrated) CAD frame (x_est = 0, theta_est = 0),
        # placing it at x_true = -offset_x, theta_true = -offset_theta relative to the true hole.
        self.x_true = -self.offset_x.copy()
        self.z_true = np.full(b, self.spec.chamfer_height_m + 1.2e-3, dtype=np.float64)
        self.theta_true = -self.offset_theta.copy()
        self.vx.fill(0.0)
        self.vz.fill(0.0)
        self.omega.fill(0.0)

        self.fx_contact.fill(0.0)
        self.fz_contact.fill(0.0)
        self.m_contact.fill(0.0)

        self.step_count.fill(0)
        self.stall_steps.fill(0.0)
        self.bore_jam_steps.fill(0)
        self.entered_bore.fill(False)
        self.succeeded.fill(False)
        self.jammed.fill(False)
        self.wedged.fill(False)
        self.episode_force_violated.fill(False)
        self.force_violation_steps.fill(0)
        self.peak_fx.fill(0.0)
        self.peak_fz.fill(0.0)
        self.peak_m.fill(0.0)
        return self.get_observations()

    @property
    def current_depth_m(self) -> FloatArray:
        """Current insertion depth inside the cylindrical bore in meters."""
        return np.maximum(0.0, -self.z_true)

    def get_nominal_wrench(self) -> FloatArray:
        """Evaluate the CAD Code-as-Policy nominal wrench in the estimated CAD frame."""
        x_est = self.x_true + self.offset_x
        theta_est = self.theta_true + self.offset_theta
        time_s = self.step_count.astype(np.float64) * self.control_dt_s
        return self.compiler.compute_nominal_wrench_batch(
            x_est_m=x_est,
            z_est_m=self.z_true,
            theta_est_rad=theta_est,
            vx_est_m_s=self.vx,
            omega_est_rad_s=self.omega,
            time_s=time_s,
            stall_steps=self.stall_steps,
        )

    def apply_shield(self, raw_wrench: FloatArray) -> FloatArray:
        """Clamp `(B, 3)` candidate wrenches through the Lean-verified polytope shield."""
        return project_shield_array(self.shield_params, raw_wrench, self.current_depth_m)

    def get_observations(self) -> FloatArray:
        """Construct normalized 10-D observations from miscalibrated pose and wrist F/T sensor."""
        s = self.spec
        x_est = self.x_true + self.offset_x
        theta_est = self.theta_true + self.offset_theta
        obs = np.stack(
            [
                x_est / 2.0e-3,
                self.z_true / s.target_depth_m,
                theta_est / math.radians(2.0),
                self.vx / 2.5e-2,
                self.vz / 2.5e-2,
                self.omega / 1.0,
                self.fx_contact / s.fx_max_n,
                self.fz_contact / s.fz_max_n,
                self.m_contact / s.m_max_nm,
                np.clip(self.stall_steps / 25.0, 0.0, 1.0),
            ],
            axis=-1,
        )
        return np.asarray(obs, dtype=np.float64)

    def _stribeck_mu(self, slip_speed: FloatArray) -> FloatArray:
        """Coulomb-Stribeck friction coefficient transitioning from stiction 1.15*mu to mu."""
        ratio = slip_speed / self.stribeck_vel_m_s
        return np.asarray(
            self.mu_coulomb * (1.0 + 0.15 * np.exp(-(ratio * ratio))), dtype=np.float64
        )

    def step(self, wrench_cmd: FloatArray) -> tuple[FloatArray, FloatArray, BoolArray]:
        """Advance all non-terminated episodes by one control interval (`substeps` substeps)."""
        s = self.spec
        u = np.asarray(wrench_cmd, dtype=np.float64)
        active = ~(self.succeeded | self.jammed)
        prev_depth = self.current_depth_m.copy()
        prev_in_bore = self.entered_bore.copy()

        dt = self.sub_dt_s
        tan_ch = math.tan(s.chamfer_angle_rad)
        sin_ch = math.sin(s.chamfer_angle_rad)
        cos_ch = math.cos(s.chamfer_angle_rad)
        capture_r = s.chamfer_capture_radius_m
        h_ch = s.chamfer_height_m
        gap = s.radial_clearance_m

        # Semi-implicit Kelvin-Voigt compliance filter weights alpha in (0, 1):
        # High Sim2Real contact stiffness k_contact -> alpha approaches 1.0, transmitting
        # unshielded command spikes directly into wrist contact force violations.
        alpha_x = self.k_contact / ((self.damping_x / dt) + self.k_contact)
        k_rot = self.k_contact * 1.2e-3
        alpha_m = k_rot / ((self.damping_theta / dt) + k_rot)
        alpha_z = self.k_contact / ((self.damping_z / dt) + self.k_contact)

        step_violated = np.zeros(self.batch_size, dtype=np.bool_)

        for _ in range(self.substeps):
            if not np.any(active):
                break

            fx_cmd = u[:, 0]
            fz_cmd = u[:, 1]
            m_cmd = u[:, 2]

            # 1. Lateral contact dynamics across flat shoulder, chamfer cone, and bore walls.
            in_bore = self.z_true <= 0.0
            in_chamfer_band = (self.z_true > 0.0) & (self.z_true <= h_ch)
            over_hole = np.abs(self.x_true) <= capture_r

            radial_limit = np.where(
                in_bore,
                gap,
                np.where(
                    in_chamfer_band & over_hole,
                    gap + np.maximum(0.0, self.z_true) / tan_ch,
                    1.0,  # Free lateral motion above hole or on flat top shoulder.
                ),
            )

            # On flat shoulder (z <= h_ch and |x| > capture_r), slip faces Stribeck friction.
            on_flat_shoulder = (~in_bore) & (self.z_true <= h_ch + 1e-5) & (~over_hole)
            mu_lat = self._stribeck_mu(np.abs(self.vx))
            flat_fric_limit = np.where(
                on_flat_shoulder, mu_lat * np.maximum(0.0, self.fz_contact), 0.0
            )
            fx_net_flat = np.where(
                np.abs(fx_cmd) <= flat_fric_limit,
                0.0,
                fx_cmd - np.sign(fx_cmd) * flat_fric_limit,
            )
            fx_effective = np.where(on_flat_shoulder, fx_net_flat, fx_cmd)

            x_free = self.x_true + (dt / self.damping_x) * fx_effective
            hits_wall_x = np.abs(x_free) > radial_limit

            # Chamfer inward normal guidance force when pressing downward into the chamfer slope.
            on_chamfer_wall = in_chamfer_band & over_hole & hits_wall_x
            mu_ch = self._stribeck_mu(np.hypot(self.vx, self.vz))
            chamfer_inward_gain = np.maximum(0.05, cos_ch * sin_ch - mu_ch * (cos_ch * cos_ch))
            chamfer_centering_dx = np.where(
                on_chamfer_wall & (fz_cmd > 0.0),
                -np.sign(x_free)
                * (dt / self.damping_x)
                * np.maximum(0.0, fz_cmd)
                * chamfer_inward_gain,
                0.0,
            )
            x_free_guided = x_free + chamfer_centering_dx
            hits_wall_x = np.abs(x_free_guided) > radial_limit

            x_clamped = np.sign(x_free_guided) * (
                radial_limit
                + (1.0 - alpha_x) * np.maximum(0.0, np.abs(x_free_guided) - radial_limit)
            )
            x_next = np.where(hits_wall_x, x_clamped, x_free_guided)

            # Convex implicit Kelvin-Voigt contact reaction update on active walls.
            fx_wall_target = np.where(hits_wall_x | on_flat_shoulder, fx_cmd, 0.0)
            fx_c_next = np.where(
                hits_wall_x,
                (1.0 - alpha_x) * self.fx_contact + alpha_x * fx_wall_target,
                np.where(
                    on_flat_shoulder,
                    (1.0 - alpha_x) * self.fx_contact
                    + alpha_x * np.clip(fx_cmd, -flat_fric_limit, flat_fric_limit),
                    0.5 * self.fx_contact,
                ),
            )

            # 2. Rotational dynamics and two-point bore wall angular constraint.
            # Notice: when tip is displaced by |x_next| inside the bore, the remaining mouth
            # clearance before two-point wall contact is (2 * gap - min(gap, |x_next|)).
            depth = np.maximum(0.0, -self.z_true)
            eff_l = np.maximum(depth, 2.5e-3)
            rem_mouth_gap = np.maximum(0.8 * gap, 2.0 * gap - np.minimum(gap, np.abs(x_next)))
            theta_gap = np.where(in_bore, rem_mouth_gap / eff_l, math.radians(8.0))
            theta_free = self.theta_true + (dt / self.damping_theta) * m_cmd
            two_point_contact = in_bore & (np.abs(theta_free) > theta_gap)
            theta_clamped = np.sign(theta_free) * (
                theta_gap + (1.0 - alpha_m) * np.maximum(0.0, np.abs(theta_free) - theta_gap)
            )
            theta_next = np.where(two_point_contact, theta_clamped, theta_free)
            m_c_next = np.where(
                two_point_contact | on_flat_shoulder,
                (1.0 - alpha_m) * self.m_contact + alpha_m * m_cmd,
                0.5 * self.m_contact,
            )

            # 3. Axial insertion dynamics with Whitney wedging and two-point jamming physics.
            mu_ax = self._stribeck_mu(np.abs(self.vz))
            # Check Whitney self-locking wedging: two-point contact at depth <= 2 * R * mu.
            newly_wedged = (
                two_point_contact
                & (depth > 0.2e-3)
                & (depth <= 2.0 * s.peg_radius_m * mu_ax)
                & (np.abs(theta_next) > (s.clearance_ratio / np.maximum(mu_ax, 1e-3)))
            )
            wedged_now = self.wedged | (active & newly_wedged)

            # Whitney Eq. (17)-(18) two-point normal load sum:
            # N_total = max(|F_x_wall|, |2 * M_wall + (L + 2 * mu * R) * F_x_wall| / L_eff).
            l_whitney = np.maximum(depth, self.shield_params.min_effective_depth_m)
            whitney_load = (
                np.abs(2.0 * m_c_next + (l_whitney + 2.0 * mu_ax * s.peg_radius_m) * fx_c_next)
                / l_whitney
            )
            normal_load = np.where(
                in_bore,
                np.maximum(np.abs(fx_c_next), whitney_load),
                np.where(on_chamfer_wall, np.abs(fx_c_next) * sin_ch, 0.0),
            )
            axial_friction = mu_ax * normal_load

            # Downward driving force (positive fz_cmd pushes toward negative z_true).
            blocked_on_shoulder = (~in_bore) & (~over_hole) & (self.z_true <= h_ch + 1e-5)
            blocked_on_chamfer = (
                in_chamfer_band & over_hole & (np.abs(x_next) > (gap + self.z_true / tan_ch + 2e-5))
            )
            axial_jammed_substep = (
                wedged_now
                | blocked_on_shoulder
                | blocked_on_chamfer
                | ((in_bore | on_chamfer_wall) & (fz_cmd <= axial_friction))
            )

            fz_net_down = np.where(axial_jammed_substep, 0.0, fz_cmd - axial_friction)
            z_next = self.z_true - (dt / self.damping_z) * fz_net_down
            # Prevent passing below flat shoulder outside capture radius.
            z_next = np.where((~in_bore) & (~over_hole), np.maximum(z_next, h_ch), z_next)
            z_next = np.maximum(z_next, -s.target_depth_m)

            fz_c_next = np.where(
                axial_jammed_substep | in_bore | on_chamfer_wall,
                (1.0 - alpha_z) * self.fz_contact + alpha_z * np.maximum(0.0, fz_cmd),
                0.5 * self.fz_contact,
            )

            # Commit active state updates.
            self.vx = np.where(active, (x_next - self.x_true) / dt, 0.0)
            self.vz = np.where(active, (z_next - self.z_true) / dt, 0.0)
            self.omega = np.where(active, (theta_next - self.theta_true) / dt, 0.0)
            self.x_true = np.where(active, x_next, self.x_true)
            self.z_true = np.where(active, z_next, self.z_true)
            self.theta_true = np.where(active, theta_next, self.theta_true)
            self.wedged = wedged_now

            self.fx_contact = np.where(active, fx_c_next, self.fx_contact)
            self.fz_contact = np.where(active, fz_c_next, self.fz_contact)
            self.m_contact = np.where(active, m_c_next, self.m_contact)

            abs_fx = np.abs(self.fx_contact)
            abs_fz = np.abs(self.fz_contact)
            abs_m = np.abs(self.m_contact)
            self.peak_fx = np.where(active, np.maximum(self.peak_fx, abs_fx), self.peak_fx)
            self.peak_fz = np.where(active, np.maximum(self.peak_fz, abs_fz), self.peak_fz)
            self.peak_m = np.where(active, np.maximum(self.peak_m, abs_m), self.peak_m)

            viol_now = active & (
                (abs_fx > s.fx_max_n + 1e-7)
                | (abs_fz > s.fz_max_n + 1e-7)
                | (abs_m > s.m_max_nm + 1e-7)
            )
            step_violated |= viol_now

        self.step_count = np.where(active, self.step_count + 1, self.step_count)
        self.episode_force_violated |= step_violated
        self.force_violation_steps += step_violated.astype(np.int32)

        new_depth = self.current_depth_m
        depth_gain = new_depth - prev_depth
        now_in_bore = self.z_true < -0.1e-3
        self.entered_bore |= now_in_bore

        stalled_ctrl = active & (depth_gain < 2.5e-5) & (self.z_true <= h_ch + 0.2e-3)
        self.stall_steps = np.where(
            active,
            np.where(stalled_ctrl, self.stall_steps + 1.0, np.maximum(0.0, self.stall_steps - 1.0)),
            self.stall_steps,
        )
        bore_stalled = active & (depth_gain < 2.0e-5) & (self.z_true <= 0.05e-3)
        self.bore_jam_steps = np.where(
            active,
            np.where(bore_stalled, self.bore_jam_steps + 1, 0),
            self.bore_jam_steps,
        )

        newly_succeeded = active & (new_depth >= s.target_depth_m - 0.15e-3)
        newly_jammed = (
            active
            & (~newly_succeeded)
            & (
                self.wedged
                | (self.bore_jam_steps >= 22)
                | ((self.step_count >= self.max_steps) & (self.stall_steps >= 16.0))
            )
        )
        self.succeeded |= newly_succeeded
        self.jammed |= newly_jammed

        timed_out = self.step_count >= self.max_steps
        done = self.succeeded | self.jammed | timed_out

        # Shaped contact-manipulation reward for policy optimization.
        progress_rew = 14.0 * (depth_gain / s.target_depth_m)
        chamfer_align_rew = np.where(
            (~now_in_bore),
            0.03 * (1.0 - np.minimum(1.0, np.abs(self.x_true) / 3.0e-3)),
            0.0,
        )
        entry_bonus = np.where((~prev_in_bore) & now_in_bore, 1.5, 0.0)
        success_bonus = np.where(newly_succeeded, 8.0, 0.0)
        jam_penalty = np.where(newly_jammed, -2.5, np.where(stalled_ctrl, -0.03, 0.0))
        overload = (
            np.maximum(0.0, np.abs(self.fx_contact) / s.fx_max_n - 0.90)
            + np.maximum(0.0, np.abs(self.fz_contact) / s.fz_max_n - 0.90)
            + np.maximum(0.0, np.abs(self.m_contact) / s.m_max_nm - 0.90)
        )
        force_cost = (
            -0.025
            * (np.square(self.fx_contact / s.fx_max_n) + np.square(self.m_contact / s.m_max_nm))
            - 0.45 * overload
        )
        reward = np.where(
            active,
            progress_rew
            + chamfer_align_rew
            + entry_bonus
            + success_bonus
            + jam_penalty
            + force_cost,
            0.0,
        )
        return (
            self.get_observations(),
            np.asarray(reward, dtype=np.float64),
            np.asarray(done, dtype=np.bool_),
        )

    def summarize(self) -> EpisodeBatchSummary:
        """Aggregate insertion rate, jamming rate, and wrist force-limit violations."""
        return EpisodeBatchSummary(
            num_episodes=self.batch_size,
            insertion_success_count=int(np.sum(self.succeeded)),
            jam_count=int(np.sum(self.jammed)),
            force_violation_episode_count=int(np.sum(self.episode_force_violated)),
            total_force_violation_steps=int(np.sum(self.force_violation_steps)),
            mean_final_depth_mm=float(np.mean(self.current_depth_m) * 1e3),
            mean_peak_fx_n=float(np.mean(self.peak_fx)),
            mean_peak_fz_n=float(np.mean(self.peak_fz)),
            mean_peak_moment_nm=float(np.mean(self.peak_m)),
        )
