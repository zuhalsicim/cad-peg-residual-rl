"""PyTorch Group Relative Policy Optimization (GRPO) for force-feedback residual assembly."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from cad_peg_residual_rl.cad_spec import CadMatingSpec
from cad_peg_residual_rl.contact_sim import DomainRandomizationConfig, VectorizedContactPegEnv

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class GrpoConfig:
    """Hyperparameters for vectorized episodic GRPO policy optimization."""

    iterations: int = 18
    group_size: int = 64
    max_steps: int = 125
    hidden_dim: int = 64
    learning_rate: float = 1.0e-2
    entropy_coef: float = 3.0e-3
    grad_clip_norm: float = 1.0
    seed: int = 42


@dataclass(frozen=True)
class TrainingHistory:
    """Recorded episodic return and insertion success progression across GRPO updates."""

    mean_returns: tuple[float, ...]
    success_rates: tuple[float, ...]
    force_violation_counts: tuple[int, ...]


class ResidualActorPolicy(nn.Module):
    """Bounded Gaussian MLP policy mapping 10-D wrist force/pose observations to 3-D wrenches."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        action_scale: tuple[float, float, float],
        *,
        hidden_dim: int = 64,
        init_std: float = 0.35,
        fz_bias: float = 0.0,
        init_gain: float = 0.08,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, act_dim),
        )
        # Residual policies initialize near zero; pure RL uses standard orthogonal gain.
        last_layer = self.net[-1]
        if isinstance(last_layer, nn.Linear):
            nn.init.orthogonal_(last_layer.weight, gain=init_gain)
            nn.init.zeros_(last_layer.bias)

        self.register_buffer(
            "action_scale",
            torch.tensor(action_scale, dtype=torch.float32),
        )
        self.register_buffer(
            "action_bias",
            torch.tensor([0.0, fz_bias, 0.0], dtype=torch.float32),
        )
        init_log_std = math.log(init_std)
        self.log_std = nn.Parameter(torch.full((act_dim,), init_log_std, dtype=torch.float32))

    def _mean_raw(self, obs: torch.Tensor) -> torch.Tensor:
        scale: torch.Tensor = self.get_buffer("action_scale")
        bias: torch.Tensor = self.get_buffer("action_bias")
        return torch.tanh(self.net(obs)) * scale + bias

    def sample_and_log_prob(
        self, obs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample stochastic wrench commands and compute Gaussian log-probabilities and entropy."""
        mean = self._mean_raw(obs)
        scale: torch.Tensor = self.get_buffer("action_scale")
        std = torch.exp(torch.clamp(self.log_std, min=-2.8, max=-0.3)) * scale
        eps = torch.randn_like(mean)
        action = (mean + std * eps).detach()
        norm_diff = (action - mean) / std
        log_two_pi = math.log(2.0 * math.pi)
        log_std_eff = torch.log(std)
        log_prob = (-0.5 * (norm_diff * norm_diff + 2.0 * log_std_eff + log_two_pi)).sum(dim=-1)
        entropy = (0.5 * (1.0 + log_two_pi) + log_std_eff).sum(dim=-1).expand(mean.shape[0])
        return action, log_prob, entropy

    def act_deterministic(self, obs_np: FloatArray) -> FloatArray:
        """Compute deterministic mean wrench commands `(B, 3)` for benchmark evaluation."""
        with torch.no_grad():
            obs_t = torch.as_tensor(obs_np, dtype=torch.float32)
            mean_t = self._mean_raw(obs_t)
            return np.asarray(mean_t.cpu().numpy(), dtype=np.float64)


def train_policy_grpo(
    spec: CadMatingSpec,
    config: GrpoConfig,
    *,
    use_nominal_cad_policy: bool,
    use_safety_shield: bool,
    domain_rand: DomainRandomizationConfig | None = None,
) -> tuple[ResidualActorPolicy, TrainingHistory]:
    """Train either a residual RL policy or a pure from-scratch RL policy via episodic GRPO."""
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)

    if use_nominal_cad_policy:
        # Bounded residual range cancels +-1.8 mm / +-2.0 deg calibration bias while
        # allowing stiff OOD contact overshoots above wrist limits when unshielded.
        action_scale = (6.8, 12.5, 0.12)
        fz_bias = 0.0
        init_std = 0.30
        init_gain = 0.08
    else:
        # Pure RL starts with standard full-range orthogonal MLP weights and no CAD prior.
        action_scale = (20.0, 14.5, 0.34)
        fz_bias = 4.5
        init_std = 0.50
        init_gain = 1.10

    policy = ResidualActorPolicy(
        obs_dim=VectorizedContactPegEnv.OBS_DIM,
        act_dim=VectorizedContactPegEnv.ACT_DIM,
        action_scale=action_scale,
        hidden_dim=config.hidden_dim,
        init_std=init_std,
        fz_bias=fz_bias,
        init_gain=init_gain,
    )
    optimizer = torch.optim.Adam(policy.parameters(), lr=config.learning_rate)

    env = VectorizedContactPegEnv(
        spec=spec,
        batch_size=config.group_size,
        domain_rand=domain_rand or DomainRandomizationConfig(),
        max_steps=config.max_steps,
    )

    returns_log: list[float] = []
    success_log: list[float] = []
    violations_log: list[int] = []
    best_return = -float("inf")
    best_state: dict[str, torch.Tensor] = copy.deepcopy(policy.state_dict())

    for _ in range(config.iterations):
        obs_np = env.reset(rng)
        done_mask = np.zeros(config.group_size, dtype=np.bool_)
        ep_returns = np.zeros(config.group_size, dtype=np.float64)
        step_log_probs: list[torch.Tensor] = []
        step_entropies: list[torch.Tensor] = []
        step_active_masks: list[torch.Tensor] = []

        for _step in range(config.max_steps):
            if np.all(done_mask):
                break
            active_t = torch.as_tensor(~done_mask, dtype=torch.float32)
            obs_t = torch.as_tensor(obs_np, dtype=torch.float32)
            act_t, logp_t, ent_t = policy.sample_and_log_prob(obs_t)
            act_np = np.asarray(act_t.detach().cpu().numpy(), dtype=np.float64)

            raw_cmd = env.get_nominal_wrench() + act_np if use_nominal_cad_policy else act_np
            exec_cmd = env.apply_shield(raw_cmd) if use_safety_shield else raw_cmd

            obs_np, rew_np, done_mask = env.step(exec_cmd)
            ep_returns += rew_np

            step_log_probs.append(logp_t)
            step_entropies.append(ent_t)
            step_active_masks.append(active_t)

        # Group-relative normalized advantage across the batch of parallel Sim2Real episodes.
        ret_mean = float(np.mean(ep_returns))
        ret_std = float(np.std(ep_returns))
        adv_np = (ep_returns - ret_mean) / max(ret_std, 1e-4)
        adv_t = torch.as_tensor(adv_np, dtype=torch.float32)

        logp_stack = torch.stack(step_log_probs, dim=0)
        ent_stack = torch.stack(step_entropies, dim=0)
        mask_stack = torch.stack(step_active_masks, dim=0)

        active_steps = torch.clamp(mask_stack.sum(dim=0), min=1.0)
        traj_logp = (logp_stack * mask_stack).sum(dim=0) / active_steps
        traj_ent = (ent_stack * mask_stack).sum(dim=0) / active_steps

        loss = -(traj_logp * adv_t).mean() - config.entropy_coef * traj_ent.mean()
        optimizer.zero_grad()
        trainable_params = [p for p in policy.parameters() if p.requires_grad]
        grads = torch.autograd.grad(loss, trainable_params)
        for param, grad in zip(trainable_params, grads, strict=True):
            param.grad = grad.detach()
        nn.utils.clip_grad_norm_(trainable_params, config.grad_clip_norm)
        optimizer.step()

        summary = env.summarize()
        returns_log.append(ret_mean)
        success_log.append(summary.insertion_success_rate)
        violations_log.append(summary.force_violation_episode_count)
        if ret_mean > best_return:
            best_return = ret_mean
            best_state = copy.deepcopy(policy.state_dict())

    policy.load_state_dict(best_state)
    history = TrainingHistory(
        mean_returns=tuple(returns_log),
        success_rates=tuple(success_log),
        force_violation_counts=tuple(violations_log),
    )
    return policy, history
