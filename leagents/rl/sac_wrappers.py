"""Residual SAC actor/critic over lerobot's transport-free Gaussian actor (0.7+).

lerobot 0.6 moved the critic, temperature, and Bellman update off ``SACPolicy``
onto the algorithm side, and renamed the policy to ``gaussian_actor``. This
module rebuilds a single-process residual SAC on top of that actor:

- a **residual actor**: ``GaussianActorPolicy`` over ``[proprio_state(8), a_base(7)]``
- a **critic ensemble** over the **full executed action** ``Q(s, a_exec)``

``ResidualSACPolicy`` subclasses ``GaussianActorPolicy`` and owns the critic /
temperature that 0.7 keeps on ``SACAlgorithm``. The two loss spots where the
parent would feed the actor's own sample into the critic instead evaluate the
composed action ``clamp(a_base + α·u, -1, 1)``.

The 15-d observation vector layout is ``[state(8), a_base(7)]`` — ``a_base``
is always the LAST ``action_dim`` entries, which is how ``_compose`` recovers it.

CVE-2026-25874: imports ``lerobot.policies.gaussian_actor`` and constants only.
Never ``lerobot.rl.actor/learner`` or ``lerobot.transport.utils``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812

from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.policies.gaussian_actor.configuration_gaussian_actor import GaussianActorConfig
from lerobot.policies.gaussian_actor.modeling_gaussian_actor import GaussianActorPolicy, MLP
from lerobot.utils.constants import ACTION, OBS_STATE

from leagents.rl.safety import assert_cve_safe


def residual_observation(state: torch.Tensor, a_base: torch.Tensor) -> dict[str, torch.Tensor]:
    """The SAC observation dict for a (batched or single) ``(state, a_base)``
    pair: ``{"observation.state": [state, a_base]}`` — ``a_base`` LAST."""
    return {OBS_STATE: torch.cat(
        [torch.atleast_2d(state.float()), torch.atleast_2d(a_base.float())], dim=-1)}


class _CriticHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list[int] | None = None):
        super().__init__()
        hidden_dims = hidden_dims or [256, 256]
        self.net = MLP(input_dim=input_dim, hidden_dims=hidden_dims, activate_final=True)
        self.output_layer = nn.Linear(hidden_dims[-1], 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output_layer(self.net(x))


class _CriticEnsemble(nn.Module):
    def __init__(self, encoder, heads: list[_CriticHead]):
        super().__init__()
        self.encoder = encoder
        self.critics = nn.ModuleList(heads)

    def forward(self, observations, actions, observation_features=None) -> torch.Tensor:
        obs_enc = self.encoder(observations, cache=observation_features)
        inputs = torch.cat([obs_enc, actions], dim=-1)
        q_values = [critic(inputs).squeeze(-1) for critic in self.critics]
        return torch.stack(q_values, dim=0)


class ResidualSACPolicy(GaussianActorPolicy):
    """Gaussian actor whose critic evaluates the composed executed action."""

    def __init__(
        self,
        config: GaussianActorConfig,
        residual_alpha: float,
        *,
        num_critics: int = 2,
        num_subsample_critics: int | None = None,
        discount: float = 0.99,
        use_backup_entropy: bool = True,
        grad_clip_norm: float = 40.0,
        critic_target_update_weight: float = 0.005,
        temperature_init: float = 1.0,
    ):
        super().__init__(config)
        if not 0.0 < residual_alpha <= 1.0:
            raise ValueError(f"residual_alpha={residual_alpha} must be in (0, 1]")
        self.residual_alpha = residual_alpha
        self._action_dim = config.output_features[ACTION].shape[0]
        self.num_critics = num_critics
        self.num_subsample_critics = num_subsample_critics
        self.discount = discount
        self.use_backup_entropy = use_backup_entropy
        self.grad_clip_norm = grad_clip_norm
        self.critic_target_update_weight = critic_target_update_weight
        self.target_entropy = -float(self._action_dim)

        encoder = self.encoder_critic
        heads = [
            _CriticHead(encoder.output_dim + self._action_dim)
            for _ in range(num_critics)
        ]
        target_heads = [
            _CriticHead(encoder.output_dim + self._action_dim)
            for _ in range(num_critics)
        ]
        self.critic_ensemble = _CriticEnsemble(encoder, heads)
        self.critic_target = _CriticEnsemble(encoder, target_heads)
        self.critic_target.load_state_dict(self.critic_ensemble.state_dict())
        self.log_alpha = nn.Parameter(torch.tensor([float(temperature_init)]).log())

    @property
    def temperature(self) -> float:
        return float(self.log_alpha.exp().item())

    def base_action_from_obs(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        """Recover ``a_base`` from the observation vector (the last action_dim dims)."""
        return observations[OBS_STATE][..., -self._action_dim:]

    def _compose(self, observations: dict[str, torch.Tensor], residual: torch.Tensor) -> torch.Tensor:
        """``a_exec = clamp(a_base + α·u, -1, 1)`` — must match ComposedPolicy
        exactly (same α, same clip), with u the tanh-squashed actor output."""
        a_base = self.base_action_from_obs(observations)
        return torch.clamp(a_base + self.residual_alpha * residual, -1.0, 1.0)

    def critic_forward(self, observations, actions, use_target=False, observation_features=None):
        critics = self.critic_target if use_target else self.critic_ensemble
        return critics(observations, actions, observation_features)

    def compute_loss_critic(
        self,
        observations,
        actions,
        rewards,
        next_observations,
        done,
        observation_features: torch.Tensor | None = None,
        next_observation_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        import einops

        with torch.no_grad():
            next_residual, next_log_probs, _ = self.actor(next_observations, next_observation_features)
            next_action_exec = self._compose(next_observations, next_residual)
            q_targets = self.critic_forward(
                observations=next_observations,
                actions=next_action_exec,
                use_target=True,
                observation_features=next_observation_features,
            )
            if self.num_subsample_critics is not None:
                indices = torch.randperm(self.num_critics)
                indices = indices[: self.num_subsample_critics]
                q_targets = q_targets[indices]
            min_q, _ = q_targets.min(dim=0)
            if self.use_backup_entropy:
                min_q = min_q - (self.log_alpha.exp() * next_log_probs)
            td_target = rewards + (1 - done) * self.discount * min_q

        q_preds = self.critic_forward(
            observations=observations,
            actions=actions,
            use_target=False,
            observation_features=observation_features,
        )
        td_target_duplicate = einops.repeat(td_target, "b -> e b", e=q_preds.shape[0])
        critics_loss = (
            F.mse_loss(input=q_preds, target=td_target_duplicate, reduction="none").mean(dim=1)
        ).sum()
        return critics_loss

    def compute_loss_actor(
        self,
        observations,
        observation_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual_pi, log_probs, _ = self.actor(observations, observation_features)
        actions_pi = self._compose(observations, residual_pi)
        q_preds = self.critic_forward(
            observations=observations,
            actions=actions_pi,
            use_target=False,
            observation_features=observation_features,
        )
        min_q_preds = q_preds.min(dim=0)[0]
        actor_loss = ((self.log_alpha.exp() * log_probs) - min_q_preds).mean()
        return actor_loss

    def compute_loss_temperature(self, observations, observation_features=None) -> torch.Tensor:
        with torch.no_grad():
            _, log_probs, _ = self.actor(observations, observation_features)
        return (-self.log_alpha.exp() * (log_probs + self.target_entropy)).mean()

    def update_target_networks(self) -> None:
        weight = self.critic_target_update_weight
        for target_p, p in zip(
            self.critic_target.parameters(), self.critic_ensemble.parameters(), strict=True
        ):
            target_p.data.copy_(p.data * weight + target_p.data * (1.0 - weight))

    def forward(self, batch, model: str = "actor"):  # type: ignore[override]
        observations = batch["state"]
        observation_features = batch.get("observation_feature")
        next_observation_features = batch.get("next_observation_feature")
        if model == "critic":
            loss = self.compute_loss_critic(
                observations,
                batch[ACTION],
                batch["reward"],
                batch["next_state"],
                batch["done"],
                observation_features,
                next_observation_features,
            )
            return {"loss_critic": loss}
        if model == "actor":
            return {"loss_actor": self.compute_loss_actor(observations, observation_features)}
        if model == "temperature":
            return {
                "loss_temperature": self.compute_loss_temperature(
                    observations, observation_features
                )
            }
        raise ValueError(f"unknown SAC forward model {model!r}")


def build_residual_sac(
    *,
    state_dim: int = 8,
    action_dim: int = 7,
    device: str = "cpu",
    residual_alpha: float = 0.1,  # 0.5 saturates & overrides the base — see ResidualRLConfig.alpha
    num_critics: int = 2,
    num_subsample_critics: int | None = None,
    discount: float = 0.99,
    residual_init_gain: float = 0.01,
    init_log_std: float = -1.0,
    grad_clip_norm: float = 40.0,
) -> ResidualSACPolicy:
    """Build the residual SAC policy: actor over ``[state, a_base]`` (state_dim
    + action_dim inputs), critic ensemble over ``(same obs, a_exec)``.

    Small-gain init (Silver'18 / ResiP): the actor's mean head is scaled by
    ``residual_init_gain`` so the deterministic residual is ≈0 at init (composed
    == base), and the std head is pinned near ``exp(init_log_std)`` so early
    stochastic residuals are moderate noise around the base action.
    """
    assert_cve_safe()
    config = GaussianActorConfig(
        input_features={OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(state_dim + action_dim,))},
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(action_dim,))},
        device=device,
        storage_device="cpu",
        num_discrete_actions=None,
        dataset_stats=None,
        normalization_mapping={
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.IDENTITY,
            "ENV": NormalizationMode.IDENTITY,
            "ACTION": NormalizationMode.IDENTITY,
        },
    )
    policy = ResidualSACPolicy(
        config,
        residual_alpha=residual_alpha,
        num_critics=num_critics,
        num_subsample_critics=num_subsample_critics,
        discount=discount,
        grad_clip_norm=grad_clip_norm,
    )
    with torch.no_grad():
        policy.actor.mean_layer.weight.mul_(residual_init_gain)
        policy.actor.mean_layer.bias.mul_(residual_init_gain)
        policy.actor.std_layer.weight.mul_(residual_init_gain)
        policy.actor.std_layer.bias.fill_(init_log_std)
    policy.to(device)
    policy.critic_ensemble.to(device)
    policy.critic_target.to(device)
    return policy


def make_residual_forward(policy: ResidualSACPolicy, *, deterministic: bool = False):
    """A ``ComposedPolicy``-compatible ``residual_forward(state, a_base)`` that
    returns the actor's PRE-tanh output (7,) on CPU — ``ComposedPolicy`` applies
    the same ``α·tanh`` the losses use, so acting and training compose identically.

    ``deterministic=True`` returns the pre-tanh mean (eval / inner gate);
    otherwise a pre-tanh sample ``mean + std·ε`` — exactly the actor's
    ``TanhMultivariateNormalDiag.rsample()`` before the tanh."""
    actor = policy.actor

    @torch.no_grad()
    def residual_forward(state, a_base) -> torch.Tensor:
        device = next(actor.parameters()).device
        obs = residual_observation(
            torch.as_tensor(state, dtype=torch.float32),
            torch.as_tensor(a_base, dtype=torch.float32),
        )
        obs = {k: v.to(device) for k, v in obs.items()}
        obs_enc = actor.encoder(obs)
        h = actor.network(obs_enc)
        mean = actor.mean_layer(h)
        if deterministic:
            pre_tanh = mean
        else:
            std = torch.exp(actor.std_layer(h))
            std = torch.clamp(std, actor.std_min, actor.std_max)
            pre_tanh = mean + std * torch.randn_like(std)
        return pre_tanh.squeeze(0).cpu()

    return residual_forward


def zero_residual(state, a_base) -> torch.Tensor:
    """Residual that is exactly 0 — composes to the pure base policy (used to
    measure the base side of the inner gate at the same chunk cadence)."""
    del state
    return torch.zeros_like(torch.as_tensor(a_base, dtype=torch.float32))
