"""Reproducible 4-controller tight-clearance Sim2Real assembly benchmark."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from cad_peg_residual_rl.cad_spec import CadMatingSpec, default_tight_peg_spec
from cad_peg_residual_rl.contact_sim import (
    DomainRandomizationConfig,
    EpisodeBatchSummary,
    VectorizedContactPegEnv,
)
from cad_peg_residual_rl.residual_rl import GrpoConfig, ResidualActorPolicy, train_policy_grpo


@dataclass(frozen=True)
class BenchmarkConfig:
    """Configuration for training and evaluating the 4 assembly controllers."""

    eval_trials: int = 200
    train_iterations: int = 18
    train_group_size: int = 64
    max_steps: int = 125
    seed: int = 42


@dataclass(frozen=True)
class ControllerMetrics:
    """Measured Sim2Real evaluation metrics for a single assembly controller."""

    controller: str
    eval_trials: int
    insertion_success_count: int
    insertion_success_pct: float
    jam_count: int
    jam_pct: float
    force_violation_episodes: int
    force_violation_steps: int
    aligned_low_friction_success_pct: float
    mean_final_depth_mm: float
    mean_peak_fx_n: float
    mean_peak_moment_nm: float


@dataclass(frozen=True)
class BenchmarkReport:
    """Complete 4-controller benchmark results and elapsed runtime."""

    spec: CadMatingSpec
    config: BenchmarkConfig
    metrics: tuple[ControllerMetrics, ...]
    elapsed_seconds: float


def evaluate_controller(
    spec: CadMatingSpec,
    *,
    controller_name: str,
    policy: ResidualActorPolicy | None,
    use_nominal_cad_policy: bool,
    use_safety_shield: bool,
    domain_rand: DomainRandomizationConfig,
    num_trials: int,
    max_steps: int,
    seed: int,
) -> EpisodeBatchSummary:
    """Evaluate a controller deterministically on `num_trials` domain-randomized episodes."""
    rng = np.random.default_rng(seed)
    env = VectorizedContactPegEnv(
        spec=spec,
        batch_size=num_trials,
        domain_rand=domain_rand,
        max_steps=max_steps,
    )
    obs_np = env.reset(rng)
    done = np.zeros(num_trials, dtype=np.bool_)

    for _ in range(max_steps):
        if np.all(done):
            break
        nom_cmd = env.get_nominal_wrench() if use_nominal_cad_policy else np.zeros((num_trials, 3))
        pol_cmd = (
            policy.act_deterministic(obs_np)
            if policy is not None
            else np.zeros((num_trials, 3), dtype=np.float64)
        )
        raw_cmd = nom_cmd + pol_cmd
        exec_cmd = env.apply_shield(raw_cmd) if use_safety_shield else raw_cmd
        obs_np, _, done = env.step(exec_cmd)

    return env.summarize()


def run_four_controller_benchmark(
    config: BenchmarkConfig | None = None,
    spec: CadMatingSpec | None = None,
) -> BenchmarkReport:
    """Train RL policies under equal sample budgets and evaluate all 4 controllers."""
    t0 = time.perf_counter()
    cfg = config or BenchmarkConfig()
    cad_spec = spec or default_tight_peg_spec()

    train_dr = DomainRandomizationConfig()
    eval_dr = DomainRandomizationConfig.sim2real_evaluation()
    aligned_dr = DomainRandomizationConfig.aligned_low_friction()

    grpo_cfg = GrpoConfig(
        iterations=cfg.train_iterations,
        group_size=cfg.train_group_size,
        max_steps=cfg.max_steps,
        seed=cfg.seed,
    )

    pure_rl_policy, _ = train_policy_grpo(
        cad_spec,
        grpo_cfg,
        use_nominal_cad_policy=False,
        use_safety_shield=False,
        domain_rand=train_dr,
    )
    residual_unshielded_policy, _ = train_policy_grpo(
        cad_spec,
        grpo_cfg,
        use_nominal_cad_policy=True,
        use_safety_shield=False,
        domain_rand=train_dr,
    )
    residual_shielded_policy, _ = train_policy_grpo(
        cad_spec,
        grpo_cfg,
        use_nominal_cad_policy=True,
        use_safety_shield=True,
        domain_rand=train_dr,
    )

    specs_to_run: list[tuple[str, ResidualActorPolicy | None, bool, bool]] = [
        ("scripted_code_as_policy", None, True, False),
        ("pure_rl_unshielded", pure_rl_policy, False, False),
        ("residual_rl_unshielded", residual_unshielded_policy, True, False),
        ("residual_rl_shielded", residual_shielded_policy, True, True),
    ]

    eval_seed = cfg.seed + 10_000
    aligned_seed = cfg.seed + 20_000
    results: list[ControllerMetrics] = []

    for name, pol, use_nom, use_shield in specs_to_run:
        sim2real_sum = evaluate_controller(
            cad_spec,
            controller_name=name,
            policy=pol,
            use_nominal_cad_policy=use_nom,
            use_safety_shield=use_shield,
            domain_rand=eval_dr,
            num_trials=cfg.eval_trials,
            max_steps=cfg.max_steps,
            seed=eval_seed,
        )
        aligned_sum = evaluate_controller(
            cad_spec,
            controller_name=name,
            policy=pol,
            use_nominal_cad_policy=use_nom,
            use_safety_shield=use_shield,
            domain_rand=aligned_dr,
            num_trials=60,
            max_steps=cfg.max_steps,
            seed=aligned_seed,
        )
        results.append(
            ControllerMetrics(
                controller=name,
                eval_trials=sim2real_sum.num_episodes,
                insertion_success_count=sim2real_sum.insertion_success_count,
                insertion_success_pct=100.0 * sim2real_sum.insertion_success_rate,
                jam_count=sim2real_sum.jam_count,
                jam_pct=100.0 * sim2real_sum.jam_rate,
                force_violation_episodes=sim2real_sum.force_violation_episode_count,
                force_violation_steps=sim2real_sum.total_force_violation_steps,
                aligned_low_friction_success_pct=100.0 * aligned_sum.insertion_success_rate,
                mean_final_depth_mm=sim2real_sum.mean_final_depth_mm,
                mean_peak_fx_n=sim2real_sum.mean_peak_fx_n,
                mean_peak_moment_nm=sim2real_sum.mean_peak_moment_nm,
            )
        )

    elapsed = time.perf_counter() - t0
    return BenchmarkReport(
        spec=cad_spec,
        config=cfg,
        metrics=tuple(results),
        elapsed_seconds=elapsed,
    )


def format_markdown_table(report: BenchmarkReport) -> str:
    """Format a Markdown benchmark summary table without em-dashes or exclamation marks."""
    lines = [
        "| Controller | Aligned Low-Friction Success | Sim2Real Insertion Success | "
        "Sim2Real Jamming Rate | Force-Limit Violation Trials | Mean Peak |F_x| (N) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in report.metrics:
        lines.append(
            f"| `{m.controller}` | {m.aligned_low_friction_success_pct:.1f}% | "
            f"{m.insertion_success_pct:.1f}% ({m.insertion_success_count}/{m.eval_trials}) | "
            f"{m.jam_pct:.1f}% ({m.jam_count}/{m.eval_trials}) | "
            f"{m.force_violation_episodes} / {m.eval_trials} | "
            f"{m.mean_peak_fx_n:.2f} |"
        )
    return "\n".join(lines)
