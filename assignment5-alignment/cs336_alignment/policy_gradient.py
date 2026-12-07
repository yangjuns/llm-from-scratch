from typing import Literal

import torch


def compute_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    response_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the on-policy loss for each token without aggregating."""
    if importance_reweighting_method != "none":
        raise NotImplementedError("Only on-policy loss without importance reweighting is supported.")
    if policy_log_probs.ndim != 2:
        raise ValueError("policy_log_probs must have shape (batch_size, sequence_length).")
    batch_size = policy_log_probs.shape[0]
    if raw_rewards_or_advantages.shape not in ((batch_size,), (batch_size, 1)):
        raise ValueError("raw_rewards_or_advantages must have shape (batch_size,) or (batch_size, 1).")

    advantages = raw_rewards_or_advantages.reshape(batch_size, 1)
    return -advantages * policy_log_probs, {}
