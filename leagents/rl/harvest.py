"""Wrap a lerobot policy so ``select_action`` applies a trained residual.

Used by ``collect_rollouts --residual-path`` (Phase 2 harvest of the composed
policy). CVE-safe: loads only ``sac_wrappers`` / ``composition``, never the
gRPC transport.
"""

from __future__ import annotations

from pathlib import Path

from leagents.rl.safety import assert_cve_safe


class ResidualCorrectedPolicy:
    """Delegates to the frozen base, then adds α·tanh(residual) per step."""

    def __init__(self, base_policy, residual_forward, alpha: float):
        self._base = base_policy
        self._residual_forward = residual_forward
        self.alpha = alpha

    def eval(self):
        self._base.eval()
        return self

    def reset(self) -> None:
        reset = getattr(self._base, "reset", None)
        if callable(reset):
            reset()

    def select_action(self, batch):
        import torch

        a_base = self._base.select_action(batch)
        if isinstance(a_base, dict) and "action" in a_base:
            a_base = a_base["action"]
        state = batch.get("observation.state")
        if state is None:
            return a_base
        if hasattr(state, "detach"):
            state_t = state.detach()
            if state_t.ndim > 1:
                state_t = state_t[0]
        else:
            state_t = torch.as_tensor(state, dtype=torch.float32)
        a_base_t = a_base.detach() if hasattr(a_base, "detach") else torch.as_tensor(a_base)
        flat_base = a_base_t.reshape(-1)[:7]
        delta = self.alpha * torch.tanh(self._residual_forward(state_t.cpu(), flat_base.cpu()))
        composed = torch.clamp(flat_base.cpu() + delta, -1.0, 1.0)
        if hasattr(a_base, "reshape"):
            out = a_base.clone() if hasattr(a_base, "clone") else composed
            if hasattr(out, "reshape"):
                flat = out.reshape(-1)
                flat[: composed.numel()] = composed.to(flat.device)
                return out
        return composed

    def __getattr__(self, name: str):
        return getattr(self._base, name)


def wrap_with_residual(policy, residual_path: str, *, device: str = "cuda"):
    """Load ``residual.pt`` from ``residual_path`` and wrap ``policy``."""
    assert_cve_safe()
    import torch

    from leagents.rl.sac_wrappers import build_residual_sac, make_residual_forward

    path = Path(residual_path)
    weights = path / "residual.pt" if path.is_dir() else path
    if not weights.exists():
        raise FileNotFoundError(f"residual weights not found: {weights}")
    blob = torch.load(weights, map_location="cpu", weights_only=False)
    alpha = float(blob.get("alpha", 0.1))
    residual = build_residual_sac(residual_alpha=alpha, device=device)
    residual.actor.load_state_dict(blob["actor"])
    residual.eval()
    return ResidualCorrectedPolicy(
        policy, make_residual_forward(residual, deterministic=True), alpha
    )
