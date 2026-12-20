"""Tests for PyTorch GRPO residual policy gradients, reproducibility, and Sim2Real improvement."""

from __future__ import annotations

import numpy as np
import torch

from cad_peg_residual_rl.benchmark import evaluate_controller
from cad_peg_residual_rl.cad_spec import default_tight_peg_spec
from cad_peg_residual_rl.contact_sim import DomainRandomizationConfig
from cad_peg_residual_rl.residual_rl import GrpoConfig, ResidualActorPolicy, train_policy_grpo


def test_residual_actor_policy_forward_and_gradient_step() -> None:
    torch.manual_seed(123)
    policy = ResidualActorPolicy(obs_dim=10, act_dim=3, action_scale=(10.0, 8.0, 0.20))
    obs = torch.randn(16, 10, dtype=torch.float32)
    action, log_prob, entropy = policy.sample_and_log_prob(obs)

    assert action.shape == (16, 3)
    assert log_prob.shape == (16,)
    assert entropy.shape == (16,)

    advantages = torch.linspace(-1.0, 1.0, steps=16, dtype=torch.float32)
    loss = -(log_prob * advantages).mean() - 1e-3 * entropy.mean()
    params = [p for p in policy.parameters() if p.requires_grad]
    grads = torch.autograd.grad(loss, params)
    assert len(grads) == len(params)
    assert all(torch.all(torch.isfinite(g)) for g in grads)
    assert any(float(torch.abs(g).sum().item()) > 0.0 for g in grads)


def test_deterministic_inference_bounded_by_action_scale() -> None:
    policy = ResidualActorPolicy(
        obs_dim=10,
        act_dim=3,
        action_scale=(11.5, 9.0, 0.21),
        fz_bias=0.0,
    )
    obs_np = np.random.default_rng(77).normal(size=(50, 10))
    act_np = policy.act_deterministic(obs_np)
    assert act_np.shape == (50, 3)
    assert np.all(np.abs(act_np[:, 0]) <= 11.5 + 1e-5)
    assert np.all(np.abs(act_np[:, 1]) <= 9.0 + 1e-5)
    assert np.all(np.abs(act_np[:, 2]) <= 0.21 + 1e-5)


def test_grpo_training_reproducible_across_identical_seeds() -> None:
    spec = default_tight_peg_spec()
    cfg = GrpoConfig(iterations=3, group_size=16, max_steps=60, seed=99)
    p1, h1 = train_policy_grpo(spec, cfg, use_nominal_cad_policy=True, use_safety_shield=True)
    p2, h2 = train_policy_grpo(spec, cfg, use_nominal_cad_policy=True, use_safety_shield=True)
    assert h1.mean_returns == h2.mean_returns
    obs = np.ones((4, 10), dtype=np.float64) * 0.25
    np.testing.assert_allclose(p1.act_deterministic(obs), p2.act_deterministic(obs))


def test_shielded_residual_rl_improves_over_scripted_policy_with_zero_violations() -> None:
    spec = default_tight_peg_spec()
    cfg = GrpoConfig(iterations=20, group_size=48, max_steps=150, seed=42)
    policy, history = train_policy_grpo(
        spec,
        cfg,
        use_nominal_cad_policy=True,
        use_safety_shield=True,
    )
    assert all(v == 0 for v in history.force_violation_counts)

    eval_dr = DomainRandomizationConfig.sim2real_evaluation()
    scripted_eval = evaluate_controller(
        spec,
        controller_name="scripted_code_as_policy",
        policy=None,
        use_nominal_cad_policy=True,
        use_safety_shield=False,
        domain_rand=eval_dr,
        num_trials=80,
        max_steps=150,
        seed=5555,
    )
    shielded_eval = evaluate_controller(
        spec,
        controller_name="residual_rl_shielded",
        policy=policy,
        use_nominal_cad_policy=True,
        use_safety_shield=True,
        domain_rand=eval_dr,
        num_trials=80,
        max_steps=150,
        seed=5555,
    )
    assert shielded_eval.force_violation_episode_count == 0
    assert shielded_eval.insertion_success_count > scripted_eval.insertion_success_count


def test_residual_rl_outperforms_pure_rl_sample_efficiency() -> None:
    spec = default_tight_peg_spec()
    cfg = GrpoConfig(iterations=18, group_size=48, max_steps=150, seed=42)
    pure_pol, _ = train_policy_grpo(
        spec, cfg, use_nominal_cad_policy=False, use_safety_shield=False
    )
    res_pol, _ = train_policy_grpo(spec, cfg, use_nominal_cad_policy=True, use_safety_shield=True)
    eval_dr = DomainRandomizationConfig.sim2real_evaluation()
    pure_eval = evaluate_controller(
        spec,
        controller_name="pure_rl_unshielded",
        policy=pure_pol,
        use_nominal_cad_policy=False,
        use_safety_shield=False,
        domain_rand=eval_dr,
        num_trials=80,
        max_steps=150,
        seed=7777,
    )
    res_eval = evaluate_controller(
        spec,
        controller_name="residual_rl_shielded",
        policy=res_pol,
        use_nominal_cad_policy=True,
        use_safety_shield=True,
        domain_rand=eval_dr,
        num_trials=80,
        max_steps=150,
        seed=7777,
    )
    assert res_eval.insertion_success_count > pure_eval.insertion_success_count
    assert pure_eval.force_violation_episode_count > 0
    assert res_eval.force_violation_episode_count == 0
